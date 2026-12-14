"""Local PortAudio front end for SGLang Omni's Magenta RealTime 3."""

import argparse
import asyncio
import base64
from collections import deque
from contextlib import nullcontext, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from itertools import count
import json
from math import ceil
import os
from pathlib import Path
from secrets import token_bytes
import select
from tempfile import TemporaryFile
from threading import Condition, Event, Lock, Thread
from time import monotonic
import traceback
from urllib.parse import unquote
import webbrowser

from .audio_devices import device_identity, scan_devices
from .live_video_feed import VIDEO_LIMITS, VIDEO_OPTIONS, VIDEO_SIZES, manage_video
from .model_paths import DEFAULT_CHECKPOINT
from .omni import MRT3_REPO, music_server_url, omni_backend
from .pcm_steering import HOP as FRAME_SAMPLES, PCMFeatures, RATE
from .preferences import Preferences

WEB = files("magentaviz.web")
PCM_FRAME_BYTES = FRAME_SAMPLES * 4
DEVICE_CAPTURE_BUFFER_SAMPLES = FRAME_SAMPLES // 2
BROWSER_OUTPUT = "browser"
BROWSER_BUFFER_OPTIONS_MS = (10, 20, 40, 60)
DEFAULT_BROWSER_BUFFER_MS = 60
CHUNK_MS = 40
CONTENT_LEAD_FRAMES = 6
LIVE_BUDGET_MS = (CONTENT_LEAD_FRAMES - 1) * CHUNK_MS
DEFAULT_HARDWARE_LATENCY_MS = 120
LATENCY_HISTORY_SECONDS = 20
MAX_IN_FLIGHT = 4
SETTINGS_ACK_TIMEOUT_SECONDS = 5
FORMAT = {"type": "audio/pcm", "rate": RATE, "channels": 2}
ROLES = ("", "bass", "drums", "other", "bass+drums", "bass+other",
         "drums+other", "bass+drums+other")
LIMITS = {
    "style_guidance_scale": (-1, 4),
    "audio_guidance_scale": (0, 2),
    "role_guidance_scale": (-1, 4),
    "temperature": (0, 2),
    "input_gain_db": (-12, 30),
    "volume": (0, 1),
}
DEFAULTS = {
    "prompt": "psychedelic jazz rock jam",
    "role": "bass+drums+other",
    "style_guidance_scale": 1.4,
    "audio_guidance_scale": 0.6,
    "role_guidance_scale": 1.4,
    "temperature": 1.0,
    "top_k": 30,
    "input_gain_db": 0,
    "volume": 0.5,
    "input_mode": "mic",
    "monitor_input": False,
}


def validate(value):
    if not isinstance(value, dict):
        raise ValueError("Send a JSON object.")
    for key, val in value.items():
        if key == "calibrate":
            valid = val is True and len(value) == 1
        elif key in ("play", "monitor_input", "video_playing", "video_enabled"):
            valid = type(val) is bool
        elif key in ("input_device", "output_device"):
            valid = (val is None or (type(val) is int and val >= 0)
                     or (key == "output_device" and val == BROWSER_OUTPUT))
        elif key == "browser_buffer_ms":
            valid = type(val) is int and val in BROWSER_BUFFER_OPTIONS_MS
        elif key == "video_size":
            valid = type(val) is int and val in VIDEO_SIZES
        elif key == "input_mode":
            valid = val in ("mic", "file")
        elif key == "prompt":
            valid = isinstance(val, str) and len(val) <= 320
        elif key == "video_prompt":
            valid = isinstance(val, str) and bool(val.strip()) and len(val) <= 320
        elif key == "video_negative_prompt":
            valid = isinstance(val, str) and len(val) <= 320
        elif key == "video_dimensions":
            valid = (isinstance(val, list) and len(val) == 2
                     and all(type(edge) is int and 32 <= edge <= 384 and edge % 32 == 0 for edge in val))
        elif key == "role":
            valid = val in ROLES
        elif key == "top_k":
            valid = type(val) is int and (val == -1 or 1 <= val <= 1024)
        elif key in LIMITS or key in VIDEO_LIMITS:
            lo, hi = LIMITS[key] if key in LIMITS else VIDEO_LIMITS[key]
            valid = type(val) in (int, float) and lo <= val <= hi
        else:
            valid = False
        if not valid:
            raise ValueError(f"Invalid value for {key}.")
    return value


def model_settings(params):
    return {
        "instructions": params["prompt"],
        "sglang": {"sampling": {
            "temperature": params["temperature"], "top_k": params["top_k"],
            "magenta_rt3": {
                "role": params["role"] or None,
                **{key: params[key] for key in (
                    "style_guidance_scale", "audio_guidance_scale", "role_guidance_scale"
                )},
            },
        }},
    }


def session_update(settings, initial=False):
    if initial:
        settings = {
            **settings, "type": "realtime", "output_modalities": ["audio"],
            "audio": {"input": {"format": FORMAT}, "output": {"format": FORMAT}},
        }
    return {"type": "session.update", "session": settings}


class TimedPlayback:
    """Render each returned frame in its fixed slot on the PortAudio sample clock."""

    def __init__(self, frames):
        self.frames = frames
        self.pending = None
        self.late = 0

    def render(self, out, position, volume):
        out.fill(0)
        end = position + len(out)
        peak = 0.0
        while True:
            if self.pending is None:
                try:
                    self.pending = self.frames.popleft()
                except IndexError:
                    break
                if self.pending[0] < position:
                    self.late += 1
            target, block, block_peak, _ = self.pending
            if target >= end:
                break
            limit = target + len(block)
            start, stop = max(position, target), min(end, limit)
            if start < stop:
                output = out[start - position:stop - position]
                output[:] = block[start - target:stop - target]
                output *= volume
                peak = max(peak, block_peak * volume)
            if limit > end:
                break
            self.pending = None
        return peak


class Player:
    def __init__(self, args, music_server, video, preferences):
        self.args = args
        self.music_server = music_server
        self.video = video
        self.preferences = preferences
        saved_buffer = preferences.values.get("browser_buffer_ms")
        self.browser_buffer_ms = (saved_buffer if type(saved_buffer) is int and saved_buffer in BROWSER_BUFFER_OPTIONS_MS
                                  else DEFAULT_BROWSER_BUFFER_MS)
        self.audio_devices, self.audio_device_error = scan_devices()
        self.audio_devices = [*self.audio_devices, {
            "id": BROWSER_OUTPUT, "name": "browser", "host": "", "input": False, "output": True,
        }]
        self.devices = {
            f"{kind}_device": self.initial_device(kind)
            for kind in ("input", "output")
        }
        self.music_model = None
        self.params = {**DEFAULTS, "prompt": args.prompt}
        self.play = args.autoplay
        self.phase = "Stopped"
        self.error = ""
        self.applied_model_settings = None
        self.pending_model_update = None
        self.input_device = self.output_device = None
        self.input_peak = self.peak = 0.0
        self.underruns = self.capture_drops = self.playback_drops = self.host_xruns = 0
        self.late_frames = 0
        self.frames = deque()
        self.frame_turnaround = deque(maxlen=50)
        self.latency_history = deque(maxlen=LATENCY_HISTORY_SECONDS * 1000 // CHUNK_MS + 4)
        self.active = self.calibrating = False
        self.audio_file = None
        self.audio_file_name = None
        self.uploading_audio = False
        self.roundtrip_samples = self.spread_samples = None
        self.lock = Lock()
        self.changed = Event()
        self.quit = Event()
        self.stop = Event()
        self.browser_audio = Condition()
        self.browser_blocks = deque(maxlen=6)
        self.browser_sequence = 0

    def publish_browser_audio(self, samples):
        import numpy as np

        block = np.rint(samples * 32768).clip(-32768, 32767).astype("<i2").tobytes()
        with self.browser_audio:
            self.browser_blocks.append(block)
            self.browser_sequence += 1
            self.browser_audio.notify_all()

    def initial_device(self, kind):
        key = f"{kind}_device"
        override = getattr(self.args, key)
        if override is not None:
            return override
        saved = self.preferences.values.get(key)
        return next((device["id"] for device in self.audio_devices
                     if device[kind] and device_identity(device) == saved), None)

    def device_preferences(self, changes):
        preferences = {}
        for key, kind in (("input_device", "input"), ("output_device", "output")):
            if key not in changes:
                continue
            index = changes[key]
            device = next((item for item in self.audio_devices if item["id"] == index and item[kind]), None)
            if index is not None and device is None:
                raise ValueError(f"The selected {kind} audio device is unavailable.")
            preferences[key] = device_identity(device) if device is not None else None
        return preferences

    def hardware_latency_samples(self):
        if self.roundtrip_samples is not None:
            return self.roundtrip_samples
        latency_ms = DEFAULT_HARDWARE_LATENCY_MS
        if self.devices["output_device"] == BROWSER_OUTPUT:
            latency_ms += self.browser_buffer_ms - DEFAULT_BROWSER_BUFFER_MS
        return RATE * latency_ms // 1000

    def update(self, changes):
        with self.lock:
            input_mode = changes.get("input_mode", self.params["input_mode"])
            source_changed = input_mode != self.params["input_mode"]
            if source_changed:
                changes.setdefault("monitor_input", input_mode == "file")
            device_preferences = self.device_preferences(changes)
            devices_changed = any(self.devices[key] != changes[key] for key in device_preferences)
            buffer_ms = changes.pop("browser_buffer_ms", self.browser_buffer_ms)
            buffer_changed = buffer_ms != self.browser_buffer_ms
            preferences = dict(device_preferences)
            if buffer_changed:
                preferences["browser_buffer_ms"] = buffer_ms
            if preferences:
                self.preferences.save(preferences)
                self.browser_buffer_ms = buffer_ms
            if device_preferences:
                self.devices = {**self.devices, **{key: changes.pop(key) for key in device_preferences}}
            browser_timing_changed = buffer_changed and self.devices["output_device"] == BROWSER_OUTPUT
            video_keys = changes.keys() & VIDEO_OPTIONS
            if video_keys:
                self.video.update({key: changes.pop(key) for key in video_keys})
                if not changes and not devices_changed and not browser_timing_changed:
                    return
            if changes.pop("calibrate", False):
                if not self.calibrating:
                    self.calibrating = True
                    self.error = ""
                    self.stop.set()
            if "play" in changes:
                requested = changes.pop("play")
                if not requested and not self.calibrating:
                    self.stop.set()
                if requested:
                    self.error = ""
                self.play = requested
            if devices_changed or browser_timing_changed:
                self.roundtrip_samples = self.spread_samples = None
            if source_changed or devices_changed or browser_timing_changed:
                self.latency_history.clear()
                self.error = ""
                if not self.calibrating:
                    self.stop.set()
            self.params = {**self.params, **changes}
            self.changed.set()

    def upload_audio(self, source, length, name):
        with self.lock:
            if self.uploading_audio:
                raise ValueError("Finish the current upload before choosing another file.")
            self.uploading_audio = True
            original_mode = self.params["input_mode"]
        staged = None
        try:
            staged = TemporaryFile()
            remaining = length
            while remaining:
                chunk = source.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("The audio upload ended early.")
                staged.write(chunk)
                remaining -= len(chunk)
            staged.flush()
            with self.lock:
                if self.quit.is_set():
                    return
                if self.audio_file is not None:
                    self.audio_file.close()
                self.audio_file, staged = staged, None
                self.audio_file_name = name
                current_mode = self.params["input_mode"]
                if current_mode == original_mode and current_mode != "file":
                    self.latency_history.clear()
                    self.params = {**self.params, "input_mode": "file", "monitor_input": True}
                if self.params["input_mode"] == "file":
                    self.error = ""
                    if not self.calibrating:
                        self.stop.set()
        finally:
            if staged is not None:
                staged.close()
            with self.lock:
                self.uploading_audio = False
                self.changed.set()

    def status(self):
        with self.lock:
            file_mode = self.params["input_mode"] == "file"
            waiting_for_file = self.play and file_mode and self.audio_file is None
            phase = "Choose an audio file" if waiting_for_file and not self.calibrating else self.phase
            hardware_latency_ms = self.hardware_latency_samples() * 1000 / RATE
            roundtrip_ms = None if file_mode else hardware_latency_ms
            now = monotonic()
            turnaround = (sorted(self.frame_turnaround.copy())
                          if self.phase == "Playing" else [])
            desired_settings = model_settings(self.params)
            pending = self.play and desired_settings != self.applied_model_settings
            submitted = self.pending_model_update
            timed_out = (pending and submitted is not None and submitted[0] == desired_settings
                         and now - submitted[1] > SETTINGS_ACK_TIMEOUT_SECONDS)
            return {
                "params": self.params, "play": self.play, "phase": phase,
                "sample_rate_hz": RATE,
                "music_model": self.music_model,
                **self.video.status(),
                "audio_devices": self.audio_devices, "audio_device_error": self.audio_device_error,
                "selected_devices": self.devices,
                "browser_buffer_ms": self.browser_buffer_ms,
                "browser_buffer_options_ms": BROWSER_BUFFER_OPTIONS_MS,
                "model_settings_pending": pending and not timed_out,
                "model_settings_error": "No confirmation from Magenta" if timed_out else "",
                "error": self.error, "input_device": self.input_device,
                "audio_file_name": self.audio_file_name, "uploading_audio": self.uploading_audio,
                "output_device": self.output_device, "input_peak": self.input_peak,
                "peak": self.peak,
                "queued_ms": len(self.frames) * CHUNK_MS,
                "target_ms": self.args.buffer_chunks * CHUNK_MS,
                "underruns": self.underruns, "host_xruns": self.host_xruns,
                "late_frames": self.late_frames,
                "dropped": self.capture_drops + self.playback_drops,
                "calibrating": self.calibrating,
                "can_calibrate": not self.calibrating and not self.audio_device_error,
                "roundtrip_ms": roundtrip_ms,
                "hardware_latency_ms": hardware_latency_ms,
                "hardware_latency_calibrated": self.roundtrip_samples is not None,
                "latency_history_seconds": LATENCY_HISTORY_SECONDS,
                "latency_history": [
                    (now - recorded_at, latency)
                    for recorded_at, latency in self.latency_history.copy()
                    if now - LATENCY_HISTORY_SECONDS <= recorded_at <= now
                ],
                "calibration_spread_ms": (None if self.spread_samples is None
                                          else self.spread_samples * 1000 / RATE),
                "capture_frame_ms": CHUNK_MS,
                "timing_budget_ms": LIVE_BUDGET_MS,
                "reply_deadline_ms": None if roundtrip_ms is None else LIVE_BUDGET_MS - roundtrip_ms,
                "frame_turnaround_p95_ms": (
                    turnaround[ceil(0.95 * len(turnaround)) - 1] if turnaround else None
                ),
            }

    def run(self):
        while not self.quit.is_set():
            audio_file = None
            try:
                with self.lock:
                    self.changed.clear()
                    calibrating = self.calibrating
                    file_mode = self.params["input_mode"] == "file"
                    can_play = self.play and (not file_mode or self.audio_file is not None)
                    self.active = calibrating or can_play
                    if self.active:
                        self.stop.clear()
                    if can_play and file_mode and not calibrating:
                        # A replacement upload may close the original handle while this session drains.
                        audio_file = os.fdopen(os.dup(self.audio_file.fileno()), "rb")
                if not self.active:
                    self.changed.wait(0.1)
                    continue
                if calibrating:
                    self.phase = "Measuring round trip"
                    self.calibrate()
                elif not self.quit.is_set():
                    self.phase = "Connecting audio"
                    asyncio.run(self.stream(audio_file))
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                traceback.print_exc()
                with self.lock:
                    if calibrating or not self.stop.is_set():
                        self.error = str(exc)
                        if not calibrating:
                            self.play = False
            finally:
                if audio_file is not None:
                    audio_file.close()
                with self.lock:
                    self.phase = "Stopped"
                    self.input_peak = self.peak = 0.0
                    self.applied_model_settings = None
                    self.pending_model_update = None
                    self.frames.clear()
                    if calibrating:
                        self.calibrating = False
                    self.active = False

    def audio_stream_settings(self, selected, file_mode=False):
        import sounddevice as sd

        devices = selected["input_device"], selected["output_device"]
        if devices[1] == BROWSER_OUTPUT:
            source = sd.query_devices(devices[0], "input")
            self.input_device = source["name"]
            return {
                "device": devices[0], "samplerate": RATE, "blocksize": FRAME_SAMPLES,
                "channels": min(2, source["max_input_channels"]),
                "dtype": "float32", "latency": "low",
            }
        sink = sd.query_devices(devices[1], "output")
        self.output_device = sink["name"]
        output_channels = min(2, sink["max_output_channels"])
        if file_mode:
            self.input_device = None
            device, channels = devices[1], output_channels
        else:
            source = sd.query_devices(devices[0], "input")
            self.input_device = source["name"]
            device, channels = devices, (min(2, source["max_input_channels"]), output_channels)
        return {
            # Some ALSA duplex devices open with automatic sizing but never deliver a callback.
            "device": device, "samplerate": RATE,
            "blocksize": FRAME_SAMPLES if file_mode else DEVICE_CAPTURE_BUFFER_SAMPLES,
            "channels": channels,
            "dtype": "float32", "latency": "low",
        }

    def calibrate(self):
        import sounddevice as sd
        from .audio_calibration import measure_round_trip

        if self.quit.is_set():
            return
        with self.lock:
            selected = self.devices
            buffer_ms = self.browser_buffer_ms
        browser_output = selected["output_device"] == BROWSER_OUTPUT
        audio = self.audio_stream_settings(selected)
        open_stream = sd.InputStream if browser_output else sd.Stream
        input_channels = audio["channels"] if browser_output else audio["channels"][0]
        result = measure_round_trip(
            lambda callback: open_stream(**audio, callback=callback),
            self.quit, RATE, FRAME_SAMPLES, input_channels,
            browser_output=self.publish_browser_audio if browser_output else None,
        )
        if result is not None:
            with self.lock:
                if selected is self.devices and (not browser_output or buffer_ms == self.browser_buffer_ms):
                    self.roundtrip_samples, self.spread_samples, _ = result

    async def stream(self, audio_file=None):
        import numpy as np
        from websockets.asyncio.client import connect
        from websockets.exceptions import ConnectionClosed

        if self.stop.is_set():
            return
        try:
            ws = await connect(self.music_server, proxy=None, open_timeout=3, close_timeout=0.5)
        except (OSError, TimeoutError):
            raise RuntimeError("Could not connect to the MRT3 websocket.") from None

        event_ids = count()
        pending_settings = {}

        async def send(event, *, model_update=None):
            event_id = f"magentaviz-{next(event_ids)}"
            if model_update is not None:
                pending_settings.clear()
                pending_settings[event_id] = model_update
                self.pending_model_update = (model_update, monotonic())
            message = {**event, "event_id": event_id}
            await ws.send(json.dumps(message, separators=(",", ":")))

        async def receive():
            try:
                event = json.loads(await asyncio.wait_for(ws.recv(), 10))
            except TimeoutError:
                raise RuntimeError("MRT3 stopped responding.") from None
            if event["type"] == "error":
                details = event["error"]
                raise RuntimeError(details.get("message", str(details)))
            return event

        async def expect(kind):
            while not self.stop.is_set():
                event = await receive()
                if event["type"] == kind:
                    return event
            raise asyncio.CancelledError

        async with ws:
            settings = model_settings(self.params)
            created = await expect("session.created")
            model = created.get("session", {}).get("model")
            if model:
                self.music_model = model
            await send(session_update(settings, initial=True))
            await expect("session.updated")
            self.applied_model_settings = settings

            file_mode = audio_file is not None
            with self.lock:
                if self.stop.is_set():
                    raise asyncio.CancelledError
                devices = self.devices
                browser_buffer_ms = self.browser_buffer_ms
                roundtrip = None if file_mode else self.hardware_latency_samples()
            browser_output = devices["output_device"] == BROWSER_OUTPUT
            if file_mode:
                audio_file.seek(0)
            video_delay = CONTENT_LEAD_FRAMES * CHUNK_MS / 1000 if file_mode else 0
            if browser_output:
                video_delay += browser_buffer_ms / 1000
            audio = (None if browser_output and file_mode
                     else self.audio_stream_settings(devices, file_mode))
            if browser_output:
                self.output_device = BROWSER_OUTPUT
                if file_mode:
                    self.input_device = None
            output_channels = 2 if browser_output else (audio["channels"] if file_mode else audio["channels"][1])
            monitor_buffer = np.empty((FRAME_SAMPLES, output_channels), dtype=np.float32)
            silence = np.zeros_like(monitor_buffer)
            # File response j anticipates input j + CONTENT_LEAD_FRAMES.
            file_accompaniment = deque([(silence, 0.0)] * CONTENT_LEAD_FRAMES) if file_mode else None
            self.underruns = self.capture_drops = self.playback_drops = self.host_xruns = 0
            self.late_frames = 0
            self.frame_turnaround.clear()
            self.latency_history.clear()
            self.phase = "Buffering"

            loop = asyncio.get_running_loop()
            available = asyncio.Event()
            playback_finished = asyncio.Event()
            capture = deque(maxlen=1 if file_mode else 3)
            if not file_mode:
                input_channels = audio["channels"] if browser_output else audio["channels"][0]
                capture_buffer = np.empty((FRAME_SAMPLES, input_channels), dtype=np.float32)
            capture_filled = 0
            file_ending = file_drained = False
            primed = False
            sent = received = 0
            inputs = deque()
            sample_position = 0
            hardware_ms = (roundtrip or 0) * 1000 / RATE
            self.frames = deque(maxlen=self.args.buffer_chunks + 2 if roundtrip is None else None)
            scheduled = TimedPlayback(self.frames) if roundtrip is not None else None
            target_delta = CONTENT_LEAD_FRAMES * FRAME_SAMPLES - (roundtrip or 0)
            queue_limit = (CONTENT_LEAD_FRAMES + 2 if scheduled else self.args.buffer_chunks + 2)

            def mix_input(outdata, source, gain_db=0):
                gain = 10 ** (gain_db / 20)
                for offset in range(0, len(outdata), FRAME_SAMPLES):
                    chunk = source[offset:offset + FRAME_SAMPLES]
                    scratch = monitor_buffer[:len(chunk)]
                    if output_channels == 1 and source.shape[1] == 2:
                        np.mean(chunk, axis=1, out=scratch[:, 0])
                    else:
                        scratch[:] = chunk
                    if gain_db:
                        scratch *= gain
                        np.clip(scratch, -1, 1, out=scratch)
                    outdata[offset:offset + len(chunk)] += scratch
                np.clip(outdata, -1, 1, out=outdata)
                return float(np.max(np.abs(outdata)))

            def capture_mic(indata, position, captured_at):
                nonlocal capture_buffer, capture_filled
                offset = 0
                while offset < len(indata):
                    count = min(FRAME_SAMPLES - capture_filled, len(indata) - offset)
                    capture_buffer[capture_filled:capture_filled + count] = indata[offset:offset + count]
                    capture_filled += count
                    offset += count
                    if capture_filled == FRAME_SAMPLES:
                        end_position = position + offset
                        end_time = captured_at - (len(indata) - offset) / RATE
                        if len(capture) == capture.maxlen:
                            self.capture_drops += 1
                        capture.append((end_position - FRAME_SAMPLES, end_time, capture_buffer))
                        capture_buffer = np.empty_like(capture_buffer)
                        capture_filled = 0
                        loop.call_soon_threadsafe(available.set)

            def audio_callback(indata, outdata, count, status):
                nonlocal primed, sample_position
                if status:
                    self.host_xruns += 1
                if self.stop.is_set():
                    outdata.fill(0)
                    return
                position = sample_position
                sample_position += count
                if not file_ending:
                    captured_at = monotonic()
                    if file_mode:
                        capture.append((position, captured_at, None))
                        loop.call_soon_threadsafe(available.set)
                    else:
                        capture_mic(indata, position, captured_at)
                params = self.params
                if scheduled:
                    self.peak = scheduled.render(outdata, position, params["volume"])
                    if params["monitor_input"]:
                        self.peak = mix_input(outdata, indata, params["input_gain_db"])
                    self.late_frames = scheduled.late
                    if position + count > target_delta:
                        self.phase = "Playing"
                    return
                if file_drained and not self.frames:
                    if file_accompaniment:
                        block, peak = file_accompaniment.popleft()
                        np.multiply(block, params["volume"], out=outdata)
                        self.peak = peak * params["volume"]
                    else:
                        self.peak = 0.0
                        outdata.fill(0)
                        loop.call_soon_threadsafe(playback_finished.set)
                    return
                if len(self.frames) >= self.args.buffer_chunks or (file_drained and self.frames):
                    primed = True
                if primed:
                    try:
                        _, block, peak, dry = self.frames.popleft()
                    except IndexError:
                        primed = False
                        self.underruns += 1
                    else:
                        volume = params["volume"]
                        np.multiply(block, volume, out=outdata)
                        self.peak = peak * volume
                        source = dry if file_mode else indata
                        if params["monitor_input"] and source is not None:
                            self.peak = mix_input(outdata, source, 0 if file_mode else params["input_gain_db"])
                        self.phase = "Playing"
                        return
                self.peak = 0.0
                outdata.fill(0)
                if not file_mode and params["monitor_input"]:
                    self.peak = mix_input(outdata, indata, params["input_gain_db"])

            def mic_callback(indata, outdata, frames, time_info, status):
                audio_callback(indata, outdata, frames, status)

            def file_callback(outdata, frames, time_info, status):
                audio_callback(None, outdata, frames, status)

            def browser_callback(indata, frames, time_info, status):
                outdata = browser_buffer[:frames]
                audio_callback(indata, outdata, frames, status)
                if not self.stop.is_set():
                    self.publish_browser_audio(outdata)

            async def clock_browser_file():
                deadline = loop.time()
                while not self.stop.is_set() and not playback_finished.is_set():
                    browser_callback(None, FRAME_SAMPLES, None, None)
                    deadline = max(deadline + FRAME_SAMPLES / RATE, loop.time())
                    await asyncio.sleep(deadline - loop.time())

            async def capture_audio():
                nonlocal settings, sent, file_ending
                while not self.stop.is_set():
                    try:
                        await asyncio.wait_for(available.wait(), 2)
                    except TimeoutError:
                        raise RuntimeError("The audio stream stopped delivering audio blocks.") from None
                    available.clear()
                    updated = model_settings(self.params)
                    if updated != settings:
                        await send(session_update(updated), model_update=updated)
                        settings = updated
                    while (capture and sent - received < MAX_IN_FLIGHT
                           and (not file_mode or sent - received + len(self.frames) < queue_limit)
                           and not self.stop.is_set()):
                        params = self.params
                        position, captured_at, block = capture.popleft()
                        pcm = None
                        if file_mode:
                            pcm = audio_file.read(PCM_FRAME_BYTES)
                            if not pcm:
                                file_ending = True
                                self.input_peak = 0.0
                                await send({"type": "sglang.input_audio.end"})
                                await playback_finished.wait()
                                return
                            pcm = pcm.ljust(PCM_FRAME_BYTES, b"\0")
                            block = np.frombuffer(pcm, "<i2").reshape(-1, 2).astype(np.float32) / 32768
                        gain = params["input_gain_db"]
                        if pcm is None or gain != 0:
                            block = np.clip(block * 10 ** (gain / 20), -1, 1)
                            stereo = np.broadcast_to(block, (FRAME_SAMPLES, 2))
                            pcm = (stereo * 32767).round().astype("<i2").tobytes()
                        self.input_peak = float(np.max(np.abs(block)))
                        inputs.append((position, captured_at, block if file_mode else None))
                        await send({
                            "type": "input_audio_buffer.append", "sglang": {"seq": sent},
                            "audio": base64.b64encode(pcm).decode(),
                        })
                        sent += 1

            async def play_audio():
                nonlocal received, file_drained
                features = None
                video_session = token_bytes(8)
                while True:
                    event = await receive()
                    if event["type"] == "session.updated":
                        acknowledged = pending_settings.pop(event.get("client_event_id"), None)
                        if acknowledged is not None:
                            self.applied_model_settings = acknowledged
                    if file_mode and event["type"] == "sglang.input_audio.drained":
                        file_drained = True
                        await playback_finished.wait()
                        return
                    if event["type"] != "response.output_audio.delta":
                        continue
                    audio = base64.b64decode(event["delta"])
                    frame_bytes = PCM_FRAME_BYTES
                    if not audio or len(audio) % frame_bytes:
                        raise RuntimeError("MRT3 returned an unexpected PCM frame size.")
                    for offset in range(0, len(audio), frame_bytes):
                        if not inputs:
                            raise RuntimeError("MRT3 returned audio before its input frame.")
                        position, captured_at, dry = inputs.popleft()
                        stereo = np.frombuffer(audio[offset:offset + frame_bytes], "<i2")
                        stereo = stereo.reshape(FRAME_SAMPLES, 2).astype(np.float32) / 32768
                        block = stereo if output_channels == 2 else stereo.mean(axis=1, keepdims=True)
                        now = monotonic()
                        turnaround_ms = (now - captured_at) * 1000
                        self.frame_turnaround.append(turnaround_ms)
                        self.latency_history.append((now, turnaround_ms + hardware_ms))
                        received += 1
                        feed = self.video.feed
                        if feed is not None:
                            if features is None:
                                features = PCMFeatures()
                            steering = features.update(stereo)
                            if feed.settings["video_playing"]:
                                feed.playback_delay = video_delay
                                feed.send_pcm_features(video_session, now, steering)
                        else:
                            features = None
                        if len(self.frames) >= queue_limit:
                            self.playback_drops += 1
                            if scheduled:
                                continue
                        peak = float(np.max(np.abs(block)))
                        if file_mode:
                            file_accompaniment.append((block, peak))
                            block, peak = file_accompaniment.popleft()
                        self.frames.append((position + target_delta, block, peak, dry))
                    available.set()

            async def wait_for_stop():
                while not self.stop.is_set():
                    await asyncio.sleep(0.05)

            workers = [capture_audio, play_audio, wait_for_stop]
            if browser_output:
                browser_buffer = np.empty_like(monitor_buffer)
            if browser_output and file_mode:
                open_stream = nullcontext()
                workers.append(clock_browser_file)
            else:
                import sounddevice as sd

                if browser_output:
                    open_stream = sd.InputStream(**audio, callback=browser_callback)
                elif file_mode:
                    open_stream = sd.OutputStream(**audio, callback=file_callback)
                else:
                    open_stream = sd.Stream(**audio, callback=mic_callback)
            with open_stream:
                tasks = [asyncio.create_task(worker()) for worker in workers]
                try:
                    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
            await send({"type": "session.close"})
            # The local server allows one session, so let Omni release its slot before restarting.
            with suppress(TimeoutError, ConnectionClosed):
                async with asyncio.timeout(2):
                    while json.loads(await ws.recv())["type"] != "session.closed":
                        pass
            if file_drained:
                with self.lock:
                    if not self.stop.is_set():
                        self.play = False


class Panel(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def reply(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, value):
        self.reply(status, json.dumps(value).encode(), "application/json")

    def local_host(self):
        return self.headers.get("Host") == self.server.authority

    def stream_meters(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.connection.settimeout(2)

        player = self.server.player
        previous = None
        last_sent = monotonic()
        try:
            while not player.quit.is_set():
                peaks = player.input_peak, player.peak
                now = monotonic()
                if peaks != previous or now - last_sent >= 10:
                    self.wfile.write(f"data: {json.dumps(peaks)}\n\n".encode())
                    self.wfile.flush()
                    previous, last_sent = peaks, now
                player.quit.wait(CHUNK_MS / 2000 if player.play else 0.25)
        except OSError:
            pass

    def do_GET(self):
        if not self.local_host():
            self.send_error(403)
        elif self.path == "/api/status":
            self.send_json(200, self.server.player.status())
        elif self.path == "/api/meters":
            self.stream_meters()
        elif self.path == "/api/browser-audio":
            self.stream_browser_audio()
        elif self.path == "/api/video.mjpg":
            feed = self.server.player.video.feed
            if feed is None:
                self.send_error(404)
            else:
                self.stream_video(feed)
        else:
            assets = {
                "/": ("index.html", "text/html"),
                "/app.css": ("app.css", "text/css"),
                "/app.js": ("app.js", "text/javascript"),
                "/browser_audio.js": ("browser_audio.js", "text/javascript"),
            }
            if self.path in assets:
                name, content_type = assets[self.path]
                self.reply(200, WEB.joinpath(name).read_bytes(), f"{content_type}; charset=utf-8")
            else:
                self.send_error(404)

    def stream_browser_audio(self):
        if self.headers.get("Sec-Fetch-Site") not in (None, "same-origin"):
            self.send_error(403)
            return
        player = self.server.player
        with player.browser_audio:
            sequence = player.browser_sequence
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.connection.settimeout(2)
        try:
            while not player.quit.is_set():
                with player.browser_audio:
                    player.browser_audio.wait_for(lambda: player.browser_sequence != sequence, timeout=1)
                    available = player.browser_sequence - sequence
                    blocks = list(player.browser_blocks)[-available:] if available else ()
                    sequence = player.browser_sequence
                if select.select([self.connection], [], [], 0)[0]:
                    return
                for block in blocks:
                    self.wfile.write(block)
        except OSError:
            pass

    def stream_video(self, video):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.connection.settimeout(2)
        sequence = 0
        try:
            while True:
                sequence, jpeg = video.wait_for_frame(sequence)
                if jpeg is None:
                    return
                if select.select([self.connection], [], [], 0)[0]:
                    return
                if not jpeg:
                    continue
                headers = (f"--frame\r\nContent-Type: image/jpeg\r\n"
                           f"Content-Length: {len(jpeg)}\r\n\r\n")
                self.wfile.write(headers.encode() + jpeg + b"\r\n")
        except OSError:
            pass

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self.local_host() or (origin is not None and origin != self.server.url):
            self.send_error(403)
            return
        if self.path not in ("/api/control", "/api/audio-file"):
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.path == "/api/audio-file":
                if length <= 0 or length % 4 or self.headers.get_content_type() != "application/octet-stream":
                    raise ValueError("Expected 48 kHz stereo PCM audio.")
                name = unquote(self.headers.get("X-Audio-Name", "")).strip()
                self.connection.settimeout(15)
                self.server.player.upload_audio(self.rfile, length, name or "Audio file")
            else:
                if not 0 < length <= 4096 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected a JSON control message.")
                changes = validate(json.loads(self.rfile.read(length)))
                self.server.player.update(changes)
        except (ValueError, RecursionError) as exc:
            self.send_json(400, {"error": str(exc)})
            return
        except OSError as exc:
            self.send_json(500, {"error": str(exc)})
            return
        self.send_json(200, self.server.player.status())


def serve_panel(args, music_server, video, preferences, music_model):
    player = Player(args, music_server, video, preferences)
    player.music_model = music_model
    worker = Thread(target=player.run, name="audio-client")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Panel) as server:
        server.player = player
        server.authority = f"127.0.0.1:{server.server_port}"
        server.url = f"http://{server.authority}"
        print(f"Magentaviz controls  {server.url}", flush=True)
        worker.start()
        try:
            if not args.no_browser:
                Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
            server.serve_forever()
        finally:
            player.quit.set()
            player.stop.set()
            player.changed.set()
            worker.join()
            with player.lock:
                if player.audio_file is not None:
                    player.audio_file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="Print the controls URL without opening it.")
    parser.add_argument("--autoplay", action="store_true", help="Start audio as soon as MRT3 is ready.")
    parser.add_argument("--port", type=int, default=0, help="Loopback HTTP port, 0 chooses a free port.")
    parser.add_argument("--list-devices", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--input-device", help=argparse.SUPPRESS)
    parser.add_argument("--output-device", "--device", help=argparse.SUPPRESS)
    server_options = parser.add_mutually_exclusive_group()
    server_options.add_argument("--music-server", metavar="URL",
                                help="Connect to an existing SGLang Omni realtime server. "
                                     "Bare local addresses use ws; other hosts use wss.")
    server_options.add_argument("--server-port", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--model-path", default=MRT3_REPO,
                        help="Hugging Face model ID or local MRT3 weights for the managed server.")
    parser.add_argument("--buffer-chunks", type=int, choices=range(1, 9), default=2,
                        metavar="1–8", help="Number of 40 ms chunks queued ahead (default 2).")
    parser.add_argument("--prompt", default=DEFAULTS["prompt"], help="Initial style prompt.")
    parser.add_argument("--video", action=argparse.BooleanOptionalAction, help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Path to the prepared Klein INT8 checkpoint.")
    parser.add_argument("--video-size", type=int, choices=VIDEO_SIZES, help=argparse.SUPPRESS)
    # Match the midpoint of the power curve in the video panel.
    parser.add_argument("--video-alpha", "--video-sigma", type=float, default=0.5 ** 0.35,
                        help="Base noise mix and denoising timestep (0–1).")
    parser.add_argument("--video-delay-ms", type=int, default=None,
                        help="Minimum time from audio generation to video display (default follows buffer size).")
    parser.add_argument("--video-prompt",
                        default="bioluminescent neon jellyfish glowing electric cyan magenta crisp macro photography",
                        help="Visual prompt for Klein.")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535 or (args.server_port is not None and not 1 <= args.server_port <= 65535):
        parser.error("Ports must be within the TCP port range.")
    if args.video_delay_ms is None:
        args.video_delay_ms = args.buffer_chunks * CHUNK_MS
    if not 0 <= args.video_delay_ms <= 1000:
        parser.error("Video delay must be between 0 and 1000 ms.")
    try:
        validate({"prompt": args.prompt, "video_prompt": args.video_prompt,
                  "video_alpha": args.video_alpha})
        address = args.music_server
        if args.server_port is not None:
            address = f"127.0.0.1:{args.server_port}"
        endpoint = music_server_url(address) if address is not None else None
    except ValueError as exc:
        parser.error(str(exc))
    for name in ("input_device", "output_device"):
        device = getattr(args, name)
        if device and device.isdecimal():
            setattr(args, name, int(device))
    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return

    try:
        preferences = Preferences()
        with omni_backend(endpoint, args.model_path) as (music_server, music_model):
            with manage_video(args, preferences) as video:
                serve_panel(args, music_server, video, preferences, music_model)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"magentaviz: {exc}\n")


if __name__ == "__main__":
    main()
