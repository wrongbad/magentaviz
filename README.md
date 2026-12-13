# Magentaviz

Magentaviz is a local jam session with fullscreen, audio-reactive visuals. Magenta RealTime 3 generates accompaniment from your microphone or an audio file. A CPU filter bank listens to the generated audio and steers an INT8 FLUX.2 klein renderer. The browser controls music, visuals, and timing.

![Neon jellyfish visuals filling the Magentaviz window behind the controls drawer](docs/screenshot.png)

*Prototype screenshot. The current app uses the audio filter bank for steering.*

## Install and run

On Linux x86-64, use Python 3.12, Git, PortAudio, a C/C++ compiler, and an NVIDIA driver with CUDA 13 support. On Ubuntu or Debian, the system packages are `git`, `build-essential`, and `libportaudio2`. Install the Python 3.12 venv package if your distribution provides it separately.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install git+https://github.com/wrongbad/magentaviz.git
magentaviz
```

First launch downloads [MRT3](https://huggingface.co/google/magenta-realtime-3), [FLUX.2 klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), and [TAEF2](https://huggingface.co/madebyollin/taef2). It prepares the Klein INT8 weights on the CPU, starts stock SGLang Omni, and opens the browser when Omni is ready. Allow several tens of GB for packages and model caches. The prepared checkpoint lives under `~/.cache/magentaviz` or `$XDG_CACHE_HOME/magentaviz` and is reused on later runs.

Click **music** in the browser to start a jam. Use the menu button to open the drawer and **video** to pause or resume visuals. Ctrl+C shuts down the app and the server it started.

```bash
magentaviz --list-devices
magentaviz --input-device 6 --output-device 7
magentaviz --video-size 256
magentaviz --no-video
```

To reuse local weights, pass `--model-path PATH` for MRT3 and `--checkpoint PATH` for a prepared FLUX transformer. Use `magentaviz-prepare --checkpoint PATH` to prepare FLUX separately. Upgrading from 0.1 prepares a fresh FLUX checkpoint for the shared dependency stack.

## Controls

- **Input.** Choose the microphone or select an audio file the browser can decode. The browser sends 48 kHz stereo PCM to the local client. Input monitoring defaults on for files and off for the microphone. Changing the source or file during playback restarts the jam automatically. Click **music** again after a file finishes to replay it.
- **Music.** Edit the style prompt or adjust the accompaniment settings while playing. Prompt edits apply after a one-second pause. Input gain affects what MRT3 hears, and volume controls the accompaniment mix.
- **Video.** The view fills the browser behind the drawer. The longest edge defaults to 384 pixels, and the shorter edge follows the viewport aspect ratio rounded to a multiple of 32. **Music theme → music tempo** changes smoothing, and **morphing → immediate** changes how strongly each update moves the image. Image and negative prompt edits update automatically. The negative prompt is a text instruction to the same encoder.
- **Timing.** The graph plots recent round-trip estimates alongside hardware latency and the 200 ms model budget. The initial hardware estimate is 120 ms. To measure it, connect your output to your input through a loopback cable or speaker and mic, turn off input monitoring, and click **calibrate**. If music was playing, it resumes afterward.

## How the video reacts

Magentaviz reads the 40 ms PCM frames from Omni's realtime WebSocket. It keeps 60 semitone filters across five octaves and projects their response into the renderer's 64-dimensional noise basis. A kick briefly increases the update strength. High-frequency onsets add sideways motion with a longer decay, for cymbals and other bright transients. The renderer carries its image latent forward and uses one INT8 FLUX denoising step per new frame. The browser displays the latest JPEG.

The audio feature extractor is in [`pcm_steering.py`](src/magentaviz/pcm_steering.py), the recurrent renderer in [`live_video.py`](src/magentaviz/live_video.py), and the browser controls in [`web/`](src/magentaviz/web/).

## Use an existing Omni server

Magentaviz installs stock SGLang Omni alongside the renderer in the same Python environment. If you manage Omni separately, start its MRT3 realtime server and attach Magentaviz to its loopback port. The [upstream MRT3 cookbook](https://sgl-project.github.io/sglang-omni/cookbook/magenta_rt3.html) covers installation and deployments.

```bash
python -m sglang_omni.cli serve --model-path google/magenta-realtime-3 \
  --variant session --enable-realtime --host 127.0.0.1 --port 8000 --max_sessions 1
# In another terminal with Magentaviz installed
magentaviz --server-port 8000
```

## Troubleshooting

- **Omni fails to start.** Check the server output in the terminal. For a separately managed server, confirm it uses `--variant session --enable-realtime` and that `--server-port` matches.
- **Video is waiting for audio.** Start music, then play an input signal or select a file. The first FLUX launch may take longer while the kernels compile.
- **CUDA out of memory.** Check GPU usage and whether another copy of Omni or the renderer is still running. Try `--video-size 256` to reduce activation memory or `--no-video` to run only the accompaniment.
- **Audio does not start.** Check `--list-devices`, try explicit device indices, and confirm the chosen hardware or desktop sound server can open a 48 kHz stream.

## Development

```bash
pip install -e .
python -m unittest discover -s tests
```

TAEF2 is by [Ollin Boer Bohan](https://github.com/madebyollin/taesd). See [its MIT notice](LICENSES/taesd.txt).
