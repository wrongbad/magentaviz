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

from .pcm_steering import JPEG_HEADER, PCM_STEERING_FORMAT

MAX_PACKET_BYTES = 128 * 1024
MAX_PENDING_FRAMES = 40
VIDEO_LIMITS = {
    "video_alpha": (0, 1),
    "video_smoothing": (0, 0.98),
}
VIDEO_PROMPT_KEYS = {"video_prompt", "video_negative_prompt"}
VIDEO_CONTROLS = VIDEO_LIMITS.keys() | VIDEO_PROMPT_KEYS | {
    "video_dimensions", "video_playing",
}
DEFAULT_NEGATIVE_PROMPT = "people, humans"


class VideoFeed:
    def __init__(self, receiver, sender, worker, directory, args):
        self.receiver = receiver
        self.sender = sender
        self.vector_path = str(directory / "vectors")
        self.worker = worker
        self.delay = args.video_delay_ms / 1000
        self.playback_delay = 0
        self.size_limit = args.video_size
        self.settings_path = directory / "settings.json"
        self.settings = {
            "video_prompt": args.video_prompt,
            "video_negative_prompt": DEFAULT_NEGATIVE_PROMPT,
            "video_alpha": args.video_alpha,
            "video_smoothing": VIDEO_LIMITS["video_smoothing"][1] / 2,
            "video_dimensions": [self.size_limit, self.size_limit],
            "video_playing": True,
            "prompt_id": 0,
        }
        self.prompt_result = {}
        self.published_at = deque(maxlen=120)
        self.ready = False
        self.condition = Condition()
        self.frame = b""
        self.sequence = 0
        self.closed = False

    def update(self, changes):
        if "video_dimensions" in changes and max(changes["video_dimensions"]) > self.size_limit:
            raise ValueError(f"The video is capped at {self.size_limit} pixels.")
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
                "video_size_limit": self.size_limit,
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
                packet = self.receiver.recv(MAX_PACKET_BYTES)
            except TimeoutError:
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
def start_video(args):
    if not args.video:
        yield None
        return

    with (
        TemporaryDirectory(prefix="magentaviz-", dir="/tmp") as temporary_directory,
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver,
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender,
    ):
        directory = Path(temporary_directory)
        receiver.bind(str(directory / "jpeg"))
        feed = VideoFeed(receiver, sender, None, directory, args)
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
            with suppress(ProcessLookupError):
                os.killpg(worker.pid, signal.SIGTERM)
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(worker.pid, signal.SIGKILL)
                worker.wait()
            thread.join()
