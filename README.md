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

To reuse local weights, pass `--model-path PATH` for MRT3 and `--checkpoint PATH` for a prepared FLUX transformer. Use `magentaviz-prepare --checkpoint PATH` to prepare FLUX separately. Upgrading from 0.1 prepares a fresh FLUX checkpoint for the shared dependency stack.

## Controls

- **Input.** Choose a microphone device or select an audio file the browser can decode. The browser sends 48 kHz stereo PCM to the local client. Input monitoring defaults on for files and off for the microphone. Changing the source, microphone, or file during playback restarts the jam automatically. Click **music** again after a file finishes to replay it.
- **Music.** Choose the playback device under **output device**. Choose **browser** to play the mix in the tab through Web Audio for tab sharing. Lower the **browser playback buffer** from 60 ms to reduce delay, at the cost of less tolerance for playback gaps. Changing the buffer restarts an active jam and clears its latency calibration. If the browser requires a click after reloading, click **music** to enable playback. Edit the style prompt or adjust accompaniment settings while playing. Prompt edits apply after a one-second pause. Input gain affects what MRT3 hears, and volume controls the accompaniment mix.
- **Video.** Choose a 256 or 384 pixel render cap in the drawer. The shorter edge follows the viewport aspect ratio, rounded to a multiple of 32. Turn off **enable visuals** to release the renderer's GPU memory. The toolbar's **video** button pauses the image. **Music theme → music tempo** changes smoothing, and **morphing → immediate** sets how strongly each update moves the image. Image and negative prompt edits apply automatically.
- **Timing.** The graph plots recent round-trip estimates alongside output latency and the 200 ms model budget. The initial estimate is 120 ms. To calibrate, route the selected output back to the selected mic input through a loopback cable or speakers, then click **calibrate**. With browser output, the test clicks play through the tab and the measurement includes its playback delay. If music was playing, it resumes afterward.

Device choices, render size, and whether visuals are enabled carry over to the next launch.

## How the video reacts

Magentaviz reads the 40 ms PCM frames from Omni's realtime WebSocket. It subtracts a running mean from the 60 semitone filters across five octaves, projects the result into 64 dimensions, and smooths the steering direction on the unit sphere. Pitch changes that are large relative to recent frames and kick onsets briefly increase the denoising step. High-frequency onsets bend the steering direction sideways with a longer decay. The renderer carries its image latent forward and uses one INT8 FLUX denoising step per active frame. The browser displays the latest JPEG.

The audio feature extractor is in [`pcm_steering.py`](src/magentaviz/pcm_steering.py), the recurrent renderer in [`live_video.py`](src/magentaviz/live_video.py), and the browser controls in [`web/`](src/magentaviz/web/).

## Use an existing Omni server

Magentaviz installs stock SGLang Omni alongside the renderer in the same Python environment. If you manage Omni separately, start its MRT3 realtime server and attach Magentaviz to its loopback port. The [upstream MRT3 cookbook](https://sgl-project.github.io/sglang-omni/cookbook/magenta_rt3.html) covers installation and deployments.

```bash
python -m sglang_omni.cli serve --model-path google/magenta-realtime-3 \
  --variant session --enable-realtime --host 127.0.0.1 --port 8000 --max_sessions 1
# In another terminal with Magentaviz installed
magentaviz --music-server localhost:8000
```

For bare addresses, loopback defaults to `ws://` and other hosts default to `wss://`. Ports 80 and 443 select plain WebSocket and TLS respectively. You can also pass an explicit WebSocket or HTTP(S) URL. An omitted path defaults to `/v1/realtime`.

## Troubleshooting

- **Omni fails to start.** Check the server output in the terminal. For a separately managed server, confirm it uses `--variant session --enable-realtime` and that the `--music-server` URL matches.
- **Video is waiting for audio.** Start music, then play an input signal or select a file. The first FLUX launch may take longer while the kernels compile.
- **CUDA out of memory.** Choose **256 pixels** in the video drawer or turn off **enable visuals** to run only the accompaniment. Check whether another copy of Omni or the renderer is running.
- **Audio does not start.** Check the input and output device selections in the drawer. Confirm the chosen devices can open a 48 kHz stream.

## Development

```bash
pip install -e .
python -m unittest discover -s tests
```

TAEF2 is by [Ollin Boer Bohan](https://github.com/madebyollin/taesd). See [its MIT notice](LICENSES/taesd.txt).
