"""Receive rendered frames and publish the latest JPEG to the local panel."""

from collections import deque
from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Condition, Thread
from time import monotonic

from .model_paths import checkpoint_ready
from .pcm_steering import JPEG_HEADER, MAX_VIDEO_PACKET_BYTES, PCM_STEERING_FORMAT

MAX_PENDING_FRAMES = 40
VIDEO_LIMITS = {
    "video_alpha": (0, 1),
    "video_smoothing": (0, 0.98),
}
VIDEO_PROMPT_KEYS = {"video_prompt", "video_negative_prompt"}
VIDEO_CONTROLS = VIDEO_LIMITS.keys() | VIDEO_PROMPT_KEYS | {
    "video_dimensions", "video_playing",
}
VIDEO_OPTIONS = VIDEO_CONTROLS | {"video_enabled", "video_size"}
VIDEO_SIZES = (256, 384)
DEFAULT_NEGATIVE_PROMPT = "people, humans"


def video_settings(args, size):
    return {
        "video_prompt": args.video_prompt,
        "video_negative_prompt": DEFAULT_NEGATIVE_PROMPT,
        "video_alpha": args.video_alpha,
        "video_smoothing": VIDEO_LIMITS["video_smoothing"][1] / 2,
        "video_dimensions": [size, size],
        "video_playing": True,
    }


class VideoFeed:
    def __init__(self, receiver, sender, directory, args, settings):
        self.receiver = receiver
        self.sender = sender
        self.vector_path = str(directory / "vectors")
        self.worker = None
        self.delay = args.video_delay_ms / 1000
        self.playback_delay = 0
        self.settings_path = directory / "settings.json"
        self.settings = {**settings, "prompt_id": 0}
        self.prompt_result = {}
        self.published_at = deque(maxlen=120)
        self.ready = False
        self.condition = Condition()
        self.frame = b""
        self.sequence = 0
        self.closed = False

    def update(self, changes):
        with self.condition:
            settings = {**self.settings, **changes}
            if changes.keys() & VIDEO_PROMPT_KEYS:
                settings["prompt_id"] += 1
            if settings == self.settings and self.settings_path.exists():
                return
            staging = self.settings_path.with_suffix(".tmp")
            staging.write_text(json.dumps(settings), encoding="utf-8")
            staging.replace(self.settings_path)
            self.settings = settings

    def send_pcm_features(self, session, received_at, features):
        packet = PCM_STEERING_FORMAT.pack(session, received_at, *features)
        with suppress(OSError):
            self.sender.sendto(packet, socket.MSG_DONTWAIT, self.vector_path)

    def status(self):
        code = self.worker.poll()
        with self.condition:
            if code is not None:
                phase = f"Video worker exited ({code}). See terminal output."
            elif not self.ready:
                phase = "Loading Klein video…"
            elif not self.settings["video_playing"]:
                phase = "Paused"
            else:
                phase = "Live" if self.sequence else "Waiting for audio"
            current_result = self.prompt_result.get("prompt_id") == self.settings["prompt_id"]
            since = monotonic() - 1
            return {
                "video": phase,
                "video_model": self.prompt_result.get("model"),
                "video_settings": {key: self.settings[key] for key in VIDEO_CONTROLS},
                "video_has_frame": bool(self.frame),
                "video_fps": sum(t > since for t in self.published_at),
                "video_prompt_pending": code is None and not current_result,
                "video_prompt_error": self.prompt_result.get("error", "") if current_result else "",
            }

    def receive(self):
        pending = deque(maxlen=MAX_PENDING_FRAMES)
        playback_delay = self.playback_delay
        while not self.closed and self.worker.poll() is None:
            if not self.settings["video_playing"]:
                pending.clear()
            if playback_delay != self.playback_delay:
                playback_delay = self.playback_delay
                pending.clear()
            now = monotonic()
            newest = None
            while pending and pending[0][0] <= now:
                _, newest = pending.popleft()
            if newest is not None:
                with self.condition:
                    if self.settings["video_playing"]:
                        self.frame = newest
                        self.sequence += 1
                        self.published_at.append(now)
                        self.condition.notify_all()

            timeout = min(0.25, max(0.001, pending[0][0] - now)) if pending else 0.25
            self.receiver.settimeout(timeout)
            try:
                packet = self.receiver.recv(MAX_VIDEO_PACKET_BYTES + 1)
            except TimeoutError:
                continue
            if len(packet) > MAX_VIDEO_PACKET_BYTES:
                continue
            if packet.startswith(b"S"):
                result = json.loads(packet[1:])
                with self.condition:
                    self.ready = True
                    self.prompt_result = result
            elif (self.settings["video_playing"] and packet.startswith(b"J")
                  and len(packet) > JPEG_HEADER.size + 1):
                generated_at, = JPEG_HEADER.unpack_from(packet, 1)
                pending.append((generated_at + self.delay + playback_delay, packet[JPEG_HEADER.size + 1:]))
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def wait_for_frame(self, sequence):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.sequence != sequence, timeout=5)
            return self.sequence, self.frame if not self.closed else None


@contextmanager
def start_video(args, settings=None):
    with (
        TemporaryDirectory(prefix="magentaviz-", dir="/tmp") as temporary_directory,
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver,
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender,
    ):
        directory = Path(temporary_directory)
        receiver.bind(str(directory / "jpeg"))
        feed = VideoFeed(receiver, sender, directory, args, settings or video_settings(args, args.video_size))
        feed.update({})
        feed.worker = worker = subprocess.Popen([
            sys.executable, "-m", "magentaviz.live_video", str(directory),
            "--checkpoint", str(args.checkpoint),
        ], start_new_session=True)
        thread = Thread(target=feed.receive, name="video-receiver")
        thread.start()
        try:
            yield feed
        finally:
            with feed.condition:
                feed.closed = True
                feed.condition.notify_all()
            stop_process(worker)
            thread.join()


def stop_process(process):
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


class VideoController:
    def __init__(self, args, preferences):
        self.args = args
        self.preferences = preferences
        saved = preferences.values
        self.enabled = args.video if args.video is not None else saved.get("video_enabled") is not False
        saved_size = saved.get("video_size")
        self.size = args.video_size or (saved_size if type(saved_size) is int and saved_size in VIDEO_SIZES else 384)
        self.settings = video_settings(args, self.size)
        self.condition = Condition()
        self.closed = False
        self.revision = 0
        self.feed = None
        self.phase = "Loading Klein video…"
        self.error = ""

    def update(self, changes):
        with self.condition:
            enabled = changes.get("video_enabled", self.enabled)
            size = changes.get("video_size", self.size)
            settings = {key: value for key, value in changes.items() if key in VIDEO_CONTROLS}
            if "video_dimensions" in settings and max(settings["video_dimensions"]) > size:
                raise ValueError(f"The video is capped at {size} pixels.")
            if size != self.size and "video_dimensions" not in settings:
                dimensions = self.settings["video_dimensions"]
                scale = size / max(dimensions)
                settings["video_dimensions"] = [max(32, round(edge * scale / 32) * 32) for edge in dimensions]
            preferences = {key: changes[key] for key in ("video_enabled", "video_size") if key in changes}
            if preferences:
                self.preferences.save(preferences)
            if self.feed is not None and enabled == self.enabled and settings:
                self.feed.update(settings)
            self.settings = {**self.settings, **settings}
            self.size = size
            if enabled != self.enabled:
                self.enabled = enabled
                self.revision += 1
                self.phase = "Loading Klein video…"
                self.error = ""
                self.feed = None
                self.condition.notify_all()

    def status(self):
        with self.condition:
            status = {
                "video_enabled": self.enabled,
                "video": self.phase if self.enabled else "Off",
                "video_settings": self.settings,
                "video_size_limit": self.size,
                "video_error": self.error,
                "video_prompt_pending": self.enabled and not self.error,
            }
            if self.feed is not None:
                status.update(self.feed.status())
            return status

    def cancelled(self, revision):
        return self.closed or self.revision != revision

    def prepare(self, revision):
        if checkpoint_ready(self.args.checkpoint):
            return
        with self.condition:
            self.phase = "Preparing Klein weights…"
        process = subprocess.Popen([
            sys.executable, "-m", "magentaviz.prepare_int8", "--checkpoint", str(self.args.checkpoint),
        ], start_new_session=True)
        try:
            with self.condition:
                while process.poll() is None and not self.cancelled(revision):
                    self.condition.wait(timeout=0.25)
                if not self.cancelled(revision) and process.returncode:
                    raise RuntimeError("Klein checkpoint preparation failed. See terminal output.")
        finally:
            stop_process(process)

    def run(self):
        attempted = -1
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or (self.enabled and self.revision != attempted))
                if self.closed:
                    return
                attempted = self.revision
            try:
                self.prepare(attempted)
                with self.condition:
                    if self.cancelled(attempted):
                        continue
                    self.phase = "Loading Klein video…"
                    settings = self.settings
                with start_video(self.args, settings) as feed:
                    with self.condition:
                        if self.cancelled(attempted):
                            continue
                        feed.update({key: value for key, value in self.settings.items() if settings[key] != value})
                        self.feed = feed
                        while feed.worker.poll() is None and not self.cancelled(attempted):
                            self.condition.wait(timeout=0.25)
                        if not self.cancelled(attempted):
                            raise RuntimeError(f"Video worker exited ({feed.worker.returncode}). See terminal output.")
            except (OSError, RuntimeError) as exc:
                with self.condition:
                    if not self.cancelled(attempted):
                        self.phase = "Video unavailable"
                        self.error = str(exc)
            finally:
                with self.condition:
                    self.feed = None


@contextmanager
def manage_video(args, preferences):
    controller = VideoController(args, preferences)
    thread = Thread(target=controller.run, name="video-controller")
    thread.start()
    try:
        yield controller
    finally:
        with controller.condition:
            controller.closed = True
            controller.condition.notify_all()
        thread.join()
