"""Extract pitch and percussion features from each 40 ms MRT3 PCM block."""

import struct

import numpy as np


PITCH_NOTES = range(36, 96)  # C2 through B6, with octaves kept separate.
PCM_STEERING_FORMAT = struct.Struct(f"<8sd{len(PITCH_NOTES) + 3}f")
JPEG_HEADER = struct.Struct("<d")
MAX_VIDEO_PACKET_BYTES = 256 * 1024
RATE = 48_000
HOP = 1920
PITCH_WINDOW = 8 * HOP
PITCH_FFT = 16384
ONSET_WINDOW = 2 * HOP
ONSET_FFT = 4096


class PCMFeatures:
    def __init__(self):
        self.history = np.zeros((PITCH_WINDOW, 2), dtype=np.float32)
        self.pitch_window = np.hanning(PITCH_WINDOW)[:, None]
        self.onset_window = np.hanning(ONSET_WINDOW)[:, None]
        centers = 440 * 2 ** ((np.asarray(PITCH_NOTES) - 69) / 12)
        # Sample each pitch filter at its center and either shoulder in semitones.
        self.pitch_bins = (centers[:, None] * 2 ** (np.array([-0.35, 0, 0.35]) / 12)
                           * PITCH_FFT / RATE)
        self.pitch_indices = self.pitch_bins.astype(int)
        self.pitch_fraction = self.pitch_bins - self.pitch_indices
        onset_hz = np.fft.rfftfreq(ONSET_FFT, 1 / RATE)
        self.kick_band = (onset_hz >= 40) & (onset_hz <= 120)
        self.crash_band = (onset_hz >= 4000) & (onset_hz <= 12000)
        self.previous_spectrum = None
        self.onset_average = np.array([0.12, 0.08])
        self.kick = self.crash = 0.0

    def update(self, stereo):
        self.history[:-HOP] = self.history[HOP:]
        self.history[-HOP:] = stereo
        spectrum = np.fft.rfft(self.history * self.pitch_window, n=PITCH_FFT, axis=0)
        magnitude = np.sqrt(np.mean(np.abs(spectrum) ** 2, axis=1))
        bins = (magnitude[self.pitch_indices] * (1 - self.pitch_fraction)
                + magnitude[self.pitch_indices + 1] * self.pitch_fraction)
        pitches = np.log1p(bins @ np.array([0.25, 0.5, 0.25]))

        spectrum = np.fft.rfft(self.history[-ONSET_WINDOW:] * self.onset_window,
                               n=ONSET_FFT, axis=0)
        onset_magnitude = np.sqrt(np.mean(np.abs(spectrum) ** 2, axis=1))
        # Suppress low-level leakage from sharp attacks in other frequency bands.
        log_spectrum = np.log1p(np.maximum(onset_magnitude - 0.012 * onset_magnitude.max(), 0))
        if self.previous_spectrum is None:
            attacks = np.zeros(2)
        else:
            rise = np.maximum(log_spectrum - self.previous_spectrum, 0)
            bands = np.array([rise[self.kick_band].mean(), rise[self.crash_band].mean()])
            attacks = np.clip((bands / self.onset_average - 1) / 3, 0, 1)
            self.onset_average = 0.98 * self.onset_average + 0.02 * np.maximum(bands, [0.08, 0.04])
        self.previous_spectrum = log_spectrum
        # E-folding times of 90 ms for kick strength and 360 ms for crash momentum.
        self.kick = max(0.64 * self.kick, attacks[0])
        self.crash = max(0.895 * self.crash, attacks[1])
        rms = np.sqrt(np.mean(stereo ** 2))
        activity = float(np.clip((rms - 0.001) / 0.012, 0, 1))
        return (*pitches, self.kick, self.crash, activity)
