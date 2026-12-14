import unittest
from unittest.mock import Mock

import numpy as np
import torch

from magentaviz.live_video import Renderer
from magentaviz.pcm_steering import HOP, PCM_STEERING_FORMAT, PITCH_NOTES, RATE, PCMFeatures


def stereo(samples):
    return np.column_stack((samples, samples)).astype(np.float32)


class PCMFeaturesTests(unittest.TestCase):
    def test_same_pitch_class_in_different_octaves_uses_different_filters(self):
        time = np.arange(HOP) / RATE
        for note in (45, 57, 69):
            with self.subTest(note=note):
                features = PCMFeatures()
                hz = 440 * 2 ** ((note - 69) / 12)
                for frame in range(10):
                    signal = 0.3 * np.sin(2 * np.pi * hz * (time + frame * HOP / RATE))
                    result = features.update(stereo(signal))
                self.assertEqual(PITCH_NOTES[np.argmax(result[:-3])], note)
                packet = PCM_STEERING_FORMAT.pack(b"test-pcm", 1.25, *result)
                np.testing.assert_allclose(PCM_STEERING_FORMAT.unpack(packet)[2:], result)

    def test_kick_and_crash_are_independent_and_decay_at_different_rates(self):
        time = np.arange(HOP) / RATE
        silence = stereo(np.zeros(HOP))
        tails = []
        for hz, channel, other in ((70, 0, 1), (8000, 1, 0)):
            features = PCMFeatures()
            for _ in range(8):
                features.update(silence)
            onset = features.update(stereo(0.4 * np.sin(2 * np.pi * hz * time)))[-3:-1]
            self.assertGreater(onset[channel], 0.5, hz)
            self.assertLess(onset[other], 0.1, hz)
            for _ in range(5):
                tail = features.update(silence)[-3:]
            self.assertEqual(tail[-1], 0)
            tails.append(tail[channel] / onset[channel])
        self.assertGreater(tails[1], tails[0])

    def test_steering_responds_to_small_pitch_changes_around_a_large_baseline(self):
        renderer = Renderer.__new__(Renderer)
        renderer.initial_state = torch.zeros(1)
        renderer.pcm_projection = torch.eye(3)[:2]
        renderer.crash_direction = torch.tensor([0.0, 0.0, 1.0])
        renderer.set_steering({"video_alpha": 0.8, "video_smoothing": 0.0})
        renderer.denoise = Mock()
        renderer.reset()

        first_pitch = torch.tensor([10.0, 10.0])
        second_pitch = torch.tensor([10.01, 10.0])
        renderer.advance_pcm(first_pitch, 0.0, 0.0, 1.0)
        initial_direction, initial_step = renderer.denoise.call_args.args
        torch.testing.assert_close(initial_step, torch.tensor(0.8))
        renderer.advance_pcm(second_pitch, 0.0, 0.0, 1.0)
        torch.testing.assert_close(renderer.denoise.call_args.args[0], torch.tensor([1.0, 0.0, 0.0]))
        renderer.advance_pcm(first_pitch, 0.0, 0.0, 1.0)
        torch.testing.assert_close(renderer.denoise.call_args.args[0], torch.tensor([-1.0, 0.0, 0.0]))

        renderer.advance_pcm(torch.tensor([20.0, 10.0]), 0.0, 0.0, 1.0)
        _, boosted_step = renderer.denoise.call_args.args
        torch.testing.assert_close(boosted_step, torch.tensor(0.92285))
        renderer.reset()
        renderer.advance_pcm(first_pitch, 0.0, 0.0, 1.0)
        torch.testing.assert_close(renderer.denoise.call_args.args[0], initial_direction)
