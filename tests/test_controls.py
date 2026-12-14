from argparse import Namespace
from collections import deque
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from magentaviz.cli import FRAME_SAMPLES, RATE, Player, validate
from magentaviz.live_video_feed import manage_video
from magentaviz.omni import music_server_url
from magentaviz.preferences import Preferences


def arguments():
    return Namespace(
        video=None, video_size=None, video_alpha=0.75, video_prompt="jellyfish",
        prompt="", autoplay=False, input_device=None, output_device=None, buffer_chunks=2,
    )


class ControlsTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"XDG_CONFIG_HOME": directory}))

    def test_audio_device_change_restarts_active_jam_and_restores_choice(self):
        devices = [
            {"id": 0, "name": "Speaker", "host": "ALSA", "input": False, "output": True},
            {"id": 1, "name": "Microphone", "host": "ALSA", "input": True, "output": False},
        ]
        with patch("magentaviz.cli.scan_devices", return_value=(devices, "")):
            player = Player(arguments(), "ws://localhost", None, Preferences())
            player.play = True
            player.roundtrip_samples = 123
            player.update(validate({"output_device": 0, "input_device": 1}))
            self.assertTrue(player.stop.is_set())
            self.assertTrue(player.play)
            self.assertIsNone(player.roundtrip_samples)
            self.assertEqual(player.devices, {"input_device": 1, "output_device": 0})
            with self.assertRaises(ValueError):
                player.update({"output_device": 1})
            self.assertEqual(player.devices["output_device"], 0)

        devices[0]["id"] = 2
        with patch("magentaviz.cli.scan_devices", return_value=(devices, "")):
            restored = Player(arguments(), "ws://localhost", None, Preferences())
            self.assertEqual(restored.devices, {"input_device": 1, "output_device": 2})

    def test_browser_is_a_persistent_output_without_portaudio_devices(self):
        video = SimpleNamespace(status=lambda: {})
        with patch("magentaviz.cli.scan_devices", return_value=([], "PortAudio unavailable")):
            player = Player(arguments(), "ws://localhost", video, Preferences())
            player.play = True
            player.update(validate({"output_device": "browser"}))
            self.assertTrue(player.play)
            self.assertTrue(player.stop.is_set())
            self.assertFalse(player.status()["can_calibrate"])
            with self.assertRaises(ValueError):
                validate({"input_device": "browser"})
            restored = Player(arguments(), "ws://localhost", video, Preferences())
            self.assertEqual(restored.devices["output_device"], "browser")

    def test_browser_buffer_change_updates_deadline_and_resets_calibration(self):
        video = SimpleNamespace(status=lambda: {})
        with patch("magentaviz.cli.scan_devices", return_value=([], "")):
            player = Player(arguments(), "ws://localhost", video, Preferences())
            player.update(validate({"output_device": "browser", "play": True}))
            original_deadline = player.status()["reply_deadline_ms"]
            player.roundtrip_samples = 6000
            player.stop.clear()
            player.update(validate({"browser_buffer_ms": 20}))
            status = player.status()
            self.assertTrue(player.stop.is_set())
            self.assertTrue(status["play"])
            self.assertFalse(status["hardware_latency_calibrated"])
            self.assertEqual(status["reply_deadline_ms"], original_deadline + 40)
            restored = Player(arguments(), "ws://localhost", video, Preferences())
            self.assertEqual(restored.browser_buffer_ms, 20)

    def test_browser_calibration_measures_the_returned_probe(self):
        video = SimpleNamespace(status=lambda: {})
        with patch("magentaviz.cli.scan_devices", return_value=([], "")):
            player = Player(arguments(), "ws://localhost", video, Preferences())
        player.update(validate({"output_device": "browser", "play": True}))
        self.assertTrue(player.status()["can_calibrate"])
        player.update(validate({"calibrate": True}))
        self.assertTrue(player.calibrating)
        self.assertTrue(player.play)

        @contextmanager
        def input_stream(*, callback, **settings):
            self.assertEqual(settings["channels"], 1)
            feedback = deque([np.zeros((FRAME_SAMPLES, 1), dtype=np.float32)] * 4)
            for _ in range(65):
                callback(feedback.popleft(), FRAME_SAMPLES, None, None)
                pcm = np.frombuffer(player.browser_blocks[-1], dtype="<i2").reshape(-1, 2)
                np.testing.assert_array_equal(pcm[:, 0], pcm[:, 1])
                feedback.append(pcm[:, :1].astype(np.float32) / 32768)
            yield SimpleNamespace(active=True, latency=0.010)

        fake_sounddevice = SimpleNamespace(
            InputStream=input_stream, Stream=None,
            query_devices=lambda *args: {"name": "loopback mic", "max_input_channels": 1},
        )
        with patch.dict("sys.modules", {"sounddevice": fake_sounddevice}):
            player.calibrate()
        self.assertEqual(player.roundtrip_samples, round(0.16 * RATE))
        self.assertEqual(player.spread_samples, 0)

    def test_video_toggle_stops_worker_and_preserves_render_settings(self):
        started, stopped = Event(), Event()
        launch_settings = []

        @contextmanager
        def worker(args, settings):
            launch_settings.append(settings)
            feed = SimpleNamespace(worker=SimpleNamespace(poll=lambda: None))
            feed.update = lambda changes: None
            try:
                started.set()
                yield feed
            finally:
                stopped.set()

        args = arguments()
        args.checkpoint = Path("/unused")
        with (
            patch("magentaviz.live_video_feed.checkpoint_ready", return_value=True),
            patch("magentaviz.live_video_feed.start_video", side_effect=worker),
            manage_video(args, Preferences()) as video,
        ):
            self.assertTrue(started.wait(2))
            video.update(validate({
                "video_enabled": False, "video_size": 256, "video_dimensions": [256, 160],
            }))
            self.assertTrue(stopped.wait(2))
            self.assertIsNone(video.feed)
            self.assertFalse(Preferences().values["video_enabled"])
            started.clear()
            video.update(validate({"video_enabled": True}))
            self.assertTrue(started.wait(2))
            self.assertEqual(launch_settings[-1]["video_dimensions"], [256, 160])


class MusicServerTests(unittest.TestCase):
    def test_infers_transport_and_preserves_explicit_endpoint(self):
        cases = {
            "localhost:8000": "ws://localhost:8000/v1/realtime",
            "[::1]:8000": "ws://[::1]:8000/v1/realtime",
            "localhost:443": "wss://localhost:443/v1/realtime",
            "music.example.com": "wss://music.example.com/v1/realtime",
            "http://192.168.1.2:8000": "ws://192.168.1.2:8000/v1/realtime",
            "https://music.example.com/api/realtime": "wss://music.example.com/api/realtime",
            "ws://localhost:8000/": "ws://localhost:8000/v1/realtime",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(music_server_url(value), expected)
