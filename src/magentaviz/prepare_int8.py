"""Build the local Klein INT8 checkpoint on the CPU."""

import argparse
from pathlib import Path
import signal
from tempfile import TemporaryDirectory

from .model_paths import DEFAULT_CHECKPOINT, FLUX_REPO, checkpoint_ready


def main():
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Directory for the prepared checkpoint.")
    checkpoint = parser.parse_args().checkpoint
    if checkpoint_ready(checkpoint):
        print(f"Klein checkpoint already exists at {checkpoint}", flush=True)
        return
    if checkpoint.exists() and (not checkpoint.is_dir() or any(checkpoint.iterdir())):
        parser.error(f"{checkpoint} already exists with a different checkpoint format. Choose another directory.")
    try:
        import torch
        from diffusers import Flux2Transformer2DModel, TorchAoConfig
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig
    except ImportError as exc:
        parser.exit(1, f"Could not import the FLUX dependencies ({exc}).\n")

    torch.set_num_threads(4)
    # Diffusers applies this config per layer. Keep the non-block projections in BF16.
    quantization = TorchAoConfig(
        Int8DynamicActivationInt8WeightConfig(),
        modules_to_not_convert=[
            "time_guidance_embed", "double_stream_modulation_img", "double_stream_modulation_txt",
            "single_stream_modulation", "x_embedder", "context_embedder", "norm_out", "proj_out",
        ],
    )
    print("Preparing Klein transformer weights on CPU…", flush=True)
    model = Flux2Transformer2DModel.from_pretrained(
        FLUX_REPO,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        quantization_config=quantization,
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint.parent, prefix=".klein-int8-") as staging:
        output = Path(staging) / "transformer"
        # Diffusers 0.37 loads local TorchAO tensor subclasses through its weights-only loader.
        model.save_pretrained(output, safe_serialization=False, max_shard_size="10GB")
        try:
            output.rename(checkpoint)
        except OSError:
            if not checkpoint_ready(checkpoint):
                raise
    print(f"Saved Klein INT8 checkpoint to {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
