# Magentaviz

Magentaviz is a local jam session with fullscreen, audio-reactive visuals. Magenta RealTime 3 generates accompaniment from your microphone or an audio file. A CPU filter bank listens to the generated audio and steers an INT8 FLUX.2 klein renderer. The browser controls music, visuals, and timing.

![Neon jellyfish visuals filling the Magentaviz window behind the controls drawer](docs/screenshot.png)

*Prototype screenshot. The current app uses the audio filter bank for steering.*

## Install and run

Use Linux x86-64, Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), and an NVIDIA GPU with a CUDA-compatible driver. The combined setup has been run on a 24 GB RTX 4090. Leave room for both models on the GPU, and allow several tens of GB on disk for weights and caches. On Ubuntu or Debian, install the system audio library and build tools.

```bash
sudo apt install git build-essential libportaudio2
git clone https://github.com/wrongbad/magentaviz.git
cd magentaviz
```

On Fedora, the corresponding packages are `git`, `gcc`, `gcc-c++`, and `portaudio`.

### 1. Start SGLang Omni

Use a separate environment for stock SGLang Omni. The checkout below pins the upstream revision that introduced MRT3, `40a54fe`. For CUDA and UCX prerequisites, see the [SGLang Omni installation guide](https://sgl-project.github.io/sglang-omni/get_started/installation.html). The [MRT3 cookbook](https://sgl-project.github.io/sglang-omni/cookbook/magenta_rt3.html) covers realtime launch and model downloads.

```bash
git init .sglang-omni
git -C .sglang-omni fetch --depth=1 https://github.com/sgl-project/sglang-omni.git 40a54feccf950cb72589efbd69e4e1cb33a93d41
git -C .sglang-omni checkout --detach FETCH_HEAD
uv venv --python 3.12 .venv-omni
uv pip install --python .venv-omni/bin/python --prerelease=allow -e ./.sglang-omni

.venv-omni/bin/python -m sglang_omni.cli serve \
  --model-path google/magenta-realtime-3 \
  --variant session --enable-realtime \
  --host 127.0.0.1 --port 8000 --max_sessions 1
```

Keep this terminal open and wait for the server to report that it is ready. Omni downloads the [MRT3 checkpoint and resources](https://huggingface.co/google/magenta-realtime-3) on first launch. To use weights you already have, pass their local directory to `--model-path`.

### 2. Install Magentaviz and prepare FLUX

In a second terminal, return to the Magentaviz checkout. The video extra installs the renderer's PyTorch, TorchAO, and Diffusers stack in its own environment.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python '.[video]'
.venv/bin/magentaviz-prepare
```

`magentaviz-prepare` downloads the [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) transformer and quantizes it on the CPU. It saves the INT8 checkpoint under `~/.cache/magentaviz/flux2-klein-4b-int8`, using `$XDG_CACHE_HOME` when set. This is a one-time step. Use the same `--checkpoint PATH` for preparation and launch to choose another location or reuse existing INT8 weights. On first video launch, the worker also downloads the FLUX text encoder, the stock VAE for latent normalization, and [TAEF2](https://huggingface.co/madebyollin/taef2) for live decoding. Downloads use the Hugging Face cache.

### 3. Open the app

```bash
.venv/bin/magentaviz
```

The app opens a browser on a loopback address. Click **music** in the toolbar to start a jam. Use **video** to pause or resume visuals and the menu button to open the drawer. Ctrl+C stops Magentaviz. Stop Omni separately in its terminal.

```bash
# Explicit panel and Omni ports
.venv/bin/magentaviz --no-browser --port 8765 --server-port 8000

# Choose a specific PortAudio device
.venv/bin/magentaviz --list-devices
.venv/bin/magentaviz --input-device 6 --output-device 7

# Reduce the longest video render edge
.venv/bin/magentaviz --video-size 256
```

For audio-only use, install with `uv pip install --python .venv/bin/python .` and run `.venv/bin/magentaviz --no-video`. This still uses the Omni server and skips FLUX preparation.

## Controls

- **Input.** Choose the microphone or select an audio file the browser can decode. The browser sends 48 kHz stereo PCM to the local client. Input monitoring defaults on for files and off for the microphone. Changing the source or file during playback restarts the jam automatically. Click **music** again after a file finishes to replay it.
- **Music.** Edit the style prompt or adjust the accompaniment settings while playing. Prompt edits apply after a one-second pause. Input gain affects what MRT3 hears, and volume controls the accompaniment mix.
- **Video.** The view fills the browser behind the drawer. The longest edge defaults to 384 pixels, and the shorter edge follows the viewport aspect ratio rounded to a multiple of 32. **Music theme → music tempo** changes smoothing, and **morphing → immediate** changes how strongly each update moves the image. Image and negative prompt edits update automatically. The negative prompt is a text instruction to the same encoder.
- **Timing.** The graph plots recent round-trip estimates alongside hardware latency and the 200 ms model budget. The initial hardware estimate is 120 ms. To measure it, connect your output to your input through a loopback cable or speaker and mic, turn off input monitoring, and click **calibrate**. If music was playing, it resumes afterward.

## How the video reacts

Magentaviz reads the 40 ms PCM frames from Omni's realtime WebSocket. It keeps 60 semitone filters across five octaves and projects their response into the renderer's 64-dimensional noise basis. A kick briefly increases the update strength. High-frequency onsets add sideways motion with a longer decay, for cymbals and other bright transients. The renderer carries its image latent forward and uses one INT8 FLUX denoising step per new frame. The browser displays the latest JPEG.

The audio feature extractor is in [`pcm_steering.py`](src/magentaviz/pcm_steering.py), the recurrent renderer in [`live_video.py`](src/magentaviz/live_video.py), and the browser controls in [`web/`](src/magentaviz/web/).

## Troubleshooting

- **Omni is unavailable.** Check that the server is running with `--variant session --enable-realtime` and that `--server-port` matches. The endpoint `http://127.0.0.1:8000/v1/realtime/capabilities` should list `magenta_rt3` among its sampling parameters.
- **Video is waiting for audio.** Start music, then play an input signal or select a file. The first FLUX launch may take longer while the kernels compile.
- **CUDA out of memory.** Check GPU usage and whether another copy of Omni or the renderer is still running. Try `--video-size 256` to reduce activation memory or `--no-video` to run only the accompaniment.
- **Audio does not start.** Check `--list-devices`, try explicit device indices, and confirm the chosen hardware or desktop sound server can open a 48 kHz stream.

## Development

```bash
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m unittest discover -s tests
```

TAEF2 is by [Ollin Boer Bohan](https://github.com/madebyollin/taesd). See [its MIT notice](LICENSES/taesd.txt).
