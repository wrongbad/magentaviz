from argparse import Namespace
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from magentaviz.cli import Player, validate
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
