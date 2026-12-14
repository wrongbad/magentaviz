"""Render audio steering with one FLUX.2 klein step per frame."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from io import BytesIO
import json
from pathlib import Path
import select
import socket
from time import monotonic
import traceback

import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline, compute_empirical_mu
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors import safe_open
from torchao.quantization.utils import recommended_inductor_config_setter
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

from . import taef2
from .model_paths import FLUX_REPO
from .pcm_steering import JPEG_HEADER, MAX_VIDEO_PACKET_BYTES, PCM_STEERING_FORMAT, PITCH_NOTES

BASIS_SIZE = 64
TEXT_LENGTH = 64
STALE_SECONDS = 0.20
DTYPE = torch.bfloat16
DEVICE = "cuda"


def image_prompt(settings):
    prompt = settings["video_prompt"]
    exclusions = settings.get("video_negative_prompt", "").strip()
    if exclusions:
        # Keep the exclusions before the description so long prompts retain them at 64 tokens.
        return f"Exclude these subjects: {exclusions.rstrip('.')}.\n{prompt}"
    return prompt


@torch.inference_mode()
def encode_prompt(prompt):
    print("Klein: encoding visual prompt on CPU", flush=True)
    tokenizer = Qwen2TokenizerFast.from_pretrained(FLUX_REPO, subfolder="tokenizer")
    encoder = Qwen3ForCausalLM.from_pretrained(FLUX_REPO, subfolder="text_encoder", dtype=DTYPE)
    return Flux2KleinPipeline._get_qwen3_prompt_embeds(
        encoder, tokenizer, prompt, max_sequence_length=TEXT_LENGTH,
    )


class Renderer:
    def __init__(self, checkpoint):
        print(f"Klein: loading local INT8 transformer from {checkpoint}", flush=True)
        # TorchAO's tensor subclasses need regular tensor dispatch while loading.
        with torch.inference_mode(False):
            self.model = Flux2Transformer2DModel.from_pretrained(
                checkpoint, torch_dtype=DTYPE, device_map={"": DEVICE},
                use_safetensors=False, local_files_only=True,
            ).eval()
        recommended_inductor_config_setter()
        self.model.compile_repeated_blocks()
        config = AutoencoderKLFlux2.load_config(FLUX_REPO, subfolder="vae")
        weights = hf_hub_download(FLUX_REPO, "vae/diffusion_pytorch_model.safetensors")
        with safe_open(weights, framework="pt") as vae:
            self.latent_mean = vae.get_tensor("bn.running_mean").to(DEVICE, DTYPE)
            variance = vae.get_tensor("bn.running_var")
            self.latent_std = (variance + config["batch_norm_eps"]).sqrt().to(DEVICE, DTYPE)
        decoder = taef2.load().decoder.to(DEVICE, DTYPE, memory_format=torch.channels_last)
        self.decode = torch.compile(decoder)
        pcm_generator = torch.Generator().manual_seed(43)
        pcm_basis = torch.randn(BASIS_SIZE, BASIS_SIZE, generator=pcm_generator)
        pcm_basis = torch.linalg.qr(pcm_basis).Q
        self.pcm_projection = pcm_basis[:len(PITCH_NOTES)]
        self.crash_direction = pcm_basis[len(PITCH_NOTES)]
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(FLUX_REPO, subfolder="scheduler")

    def set_size(self, dimensions, embedding):
        width, height = dimensions
        self.grid_width, self.grid_height = width // 16, height // 16
        self.image_ids = torch.cartesian_prod(
            torch.arange(1), torch.arange(self.grid_height), torch.arange(self.grid_width), torch.arange(1),
        ).unsqueeze(0).to(DEVICE)
        generator = torch.Generator(device=DEVICE).manual_seed(42)
        shape = (1, self.grid_width * self.grid_height, self.model.config.in_channels)
        self.noise = torch.randn(shape, device=DEVICE, dtype=DTYPE, generator=generator)
        self.noise_basis = torch.randn(
            BASIS_SIZE, *shape[1:], device=DEVICE, generator=generator,
        )

        print(f"Klein: initializing the prompt latent at {width}×{height}", flush=True)
        self.set_prompt(embedding)

    def set_steering(self, settings):
        self.alpha = settings["video_alpha"]
        self.smoothing = settings["video_smoothing"]

    def set_prompt(self, embedding):
        prompt = embedding.to(DEVICE)
        text_ids = Flux2KleinPipeline._prepare_text_ids(prompt).to(DEVICE)
        shape = self.noise.shape
        scheduler = self.scheduler
        scheduler.set_timesteps(
            4, device=DEVICE, sigmas=[1.0, 0.75, 0.5, 0.25],
            mu=compute_empirical_mu(shape[1], 4),
        )
        scheduler.set_begin_index(0)
        base = self.noise
        for timestep in scheduler.timesteps:
            velocity = self.velocity(base, timestep.reshape(1).to(DTYPE) / 1000, prompt, text_ids)
            base = scheduler.step(velocity, timestep, base, return_dict=False)[0]
        self.prompt = prompt
        self.text_ids = text_ids
        self.initial_state = base
        self.reset()

    def reset(self):
        self.state = self.initial_state.float()
        self.pitch_mean = None
        self.previous_pitches = None
        self.pitch_step_average = 1.0
        self.steering_frames = 0
        self.steering_direction = None

    def velocity(self, latent, timestep, prompt, text_ids):
        torch.compiler.cudagraph_mark_step_begin()
        return self.model(
            hidden_states=latent.contiguous(),
            timestep=timestep,
            guidance=None,
            encoder_hidden_states=prompt,
            txt_ids=text_ids,
            img_ids=self.image_ids,
            return_dict=False,
        )[0]

    def advance_pcm(self, pitches, kick, crash, activity):
        if activity <= 0:
            return

        flux = 0.0
        if self.pitch_mean is None:
            self.pitch_mean = pitches
            centered = pitches
        else:
            step = (pitches - self.previous_pitches).norm().item()
            self.pitch_step_average = 0.96 * self.pitch_step_average + 0.04 * max(step, 1e-4)
            flux = min(step / self.pitch_step_average, 2.5)
            mean_rate = 0.15 if self.steering_frames < 20 else 0.008
            self.pitch_mean = self.pitch_mean.lerp(pitches, mean_rate)
            centered = pitches - self.pitch_mean
        self.previous_pitches = pitches
        self.steering_frames += 1

        harmony = centered @ self.pcm_projection
        magnitude = harmony.norm()
        if magnitude > 1e-6:
            harmony = harmony / magnitude
            if self.steering_direction is not None:
                harmony = harmony.lerp(self.steering_direction, self.smoothing)
            blended_norm = harmony.norm()
            if blended_norm > 1e-6:
                self.steering_direction = harmony / blended_norm

        direction = self.steering_direction
        if direction is None:
            return
        # A crash briefly bends the noise direction sideways while its envelope decays.
        lateral = self.crash_direction - (self.crash_direction @ direction) * direction
        coefficients = direction + 0.40 * crash * lateral
        coefficients = coefficients / coefficients.norm()
        timestep = min(max(self.alpha + 0.65 * 0.14 * max(0.0, flux - 1.15), 0.20), 0.98)
        timestep = min(timestep + 0.55 * (1 - timestep) * kick, 0.98)
        self.denoise(coefficients, pitches.new_tensor(timestep * activity))

    def denoise(self, coefficients, timestep):
        # The incoming audio is already on the CPU. Transfer only its projection and timestep.
        conditioning = torch.cat((coefficients, timestep.reshape(1))).to(DEVICE)
        noise = torch.einsum("k,knc->nc", conditioning[:-1], self.noise_basis).unsqueeze(0)
        timestep = conditioning[-1]
        noised = self.state.lerp(noise, timestep)
        velocity = self.velocity(
            noised.to(DTYPE), timestep.reshape(1).to(DTYPE), self.prompt, self.text_ids,
        )
        self.state = noised - timestep * velocity.float()

    def render(self, pitches, kick, crash, activity):
        self.advance_pcm(pitches, kick, crash, activity)
        return self.render_jpeg()

    def render_jpeg(self):
        unscaled = self.state.to(DTYPE) * self.latent_std + self.latent_mean
        patches = unscaled.transpose(1, 2).reshape(1, -1, self.grid_height, self.grid_width)
        latent = Flux2KleinPipeline._unpatchify_latents(patches)
        # The weight-only TAEF2 module omits the reference decoder's input clamp.
        latent = ((latent / 3).tanh() * 3).contiguous(memory_format=torch.channels_last)
        rgb = self.decode(latent)[0].permute(1, 2, 0)
        pixels = rgb.float().clamp_(0, 1).mul_(255).round_().byte().contiguous().cpu().numpy()
        output = BytesIO()
        Image.fromarray(pixels).save(output, format="JPEG", quality=92)
        return output.getvalue()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.exit(1, "Klein video requires a CUDA GPU.\n")
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(4)

    settings_path = args.socket_dir / "settings.json"
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as frames, ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="klein-prompt",
    ) as executor:
        # Unix datagrams are limited by the sending socket's buffer.
        frames.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, MAX_VIDEO_PACKET_BYTES)
        frames.bind(str(args.socket_dir / "vectors"))
        jpeg_path = str(args.socket_dir / "jpeg")
        settings = json.loads(settings_path.read_text())
        attempted_prompt_id = settings["prompt_id"]
        active_prompt = image_prompt(settings)
        embedding = encode_prompt(active_prompt)
        renderer = Renderer(args.checkpoint)
        settings_version = settings_path.stat().st_mtime_ns
        settings = json.loads(settings_path.read_text())
        renderer.set_steering(settings)
        renderer.set_size(settings["video_dimensions"], embedding)
        renderer.render(torch.ones(len(PITCH_NOTES)), 0.0, 0.0, 1.0)
        renderer.render(torch.ones(len(PITCH_NOTES)), 0.2, 0.2, 1.0)
        renderer.reset()

        def report_prompt(prompt_id, error=""):
            result = json.dumps({"prompt_id": prompt_id, "error": error, "model": f"{FLUX_REPO} (INT8)"}).encode()
            frames.sendto(b"S" + result, jpeg_path)

        report_prompt(attempted_prompt_id)
        print("Klein: ready for audio frames", flush=True)
        previous_session = None
        encoding = None

        while True:
            version = settings_path.stat().st_mtime_ns
            if version != settings_version:
                updated = json.loads(settings_path.read_text())
                if any(updated[key] != settings[key] for key in (
                    "video_alpha", "video_smoothing"
                )):
                    renderer.set_steering(updated)
                if updated["video_dimensions"] != settings["video_dimensions"]:
                    renderer.set_size(updated["video_dimensions"], renderer.prompt)
                settings, settings_version = updated, version
            if encoding is not None and encoding.done():
                if attempted_prompt_id == settings["prompt_id"]:
                    try:
                        renderer.set_prompt(encoding.result())
                        active_prompt = image_prompt(settings)
                        report_prompt(attempted_prompt_id)
                    except Exception:
                        traceback.print_exc()
                        report_prompt(attempted_prompt_id, "Image prompt failed. See terminal output.")
                encoding = None
            if encoding is None and attempted_prompt_id != settings["prompt_id"]:
                attempted_prompt_id = settings["prompt_id"]
                updated_prompt = image_prompt(settings)
                if active_prompt == updated_prompt:
                    report_prompt(attempted_prompt_id)
                else:
                    encoding = executor.submit(encode_prompt, updated_prompt)

            if not select.select([frames], [], [], 0.05)[0]:
                continue
            packet_size = PCM_STEERING_FORMAT.size
            packet = frames.recv(packet_size + 1)
            while True:
                try:
                    next_packet = frames.recv(packet_size + 1, socket.MSG_DONTWAIT)
                except BlockingIOError:
                    break
                if len(next_packet) == packet_size:
                    packet = next_packet
            if not settings["video_playing"] or len(packet) != packet_size:
                continue
            session, generated_at, *values = PCM_STEERING_FORMAT.unpack(packet)
            if monotonic() - generated_at > STALE_SECONDS:
                continue
            if session != previous_session:
                renderer.reset()
            pitches = torch.tensor(values[:-3], dtype=torch.float32)
            jpeg = renderer.render(pitches, *values[-3:])
            previous_session = session
            with suppress(OSError):
                frames.sendto(b"J" + JPEG_HEADER.pack(generated_at) + jpeg, socket.MSG_DONTWAIT, jpeg_path)


if __name__ == "__main__":
    main()
