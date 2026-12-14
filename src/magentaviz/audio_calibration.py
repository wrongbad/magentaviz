"""Measure local output-to-input delay using short, quiet audio probes."""

from threading import Event
from time import monotonic

import numpy as np


def probe_signal(rate):
    time = np.arange(round(0.008 * rate)) / rate
    frequency_slope = (5500 - 550) / 0.008
    return (0.1 * np.hanning(len(time)) * np.sin(
        2 * np.pi * (550 * time + 0.5 * frequency_slope * time**2)
    )).astype(np.float32)


def measure_recording(recorded, probe, starts, rate):
    """Return round-trip samples and the spread of repeatable echoes."""
    search_samples = round(rate * 0.35)
    tolerance = round(rate * 0.002)
    probe_energy = float(np.dot(probe, probe))
    delays = []
    for start in starts:
        best = (0.0, 0)
        for channel in recorded[start:start + search_samples + len(probe)].T:
            corr = np.abs(np.correlate(channel, probe, mode="valid"))
            delay = int(np.argmax(corr))
            power = float(corr[delay])
            echo = channel[delay:delay + len(probe)]
            echo_energy = float(np.dot(echo, echo))
            if (power > best[0] and power / probe_energy >= 0.01 and
                    power >= 0.18 * np.sqrt(probe_energy * echo_energy)):
                best = (power, delay)
        if best[0]:
            delays.append(best[1])

    if delays:
        consistent = max(
            ([delay for delay in delays if start <= delay <= start + tolerance]
             for start in delays),
            key=len,
        )
        if len(consistent) >= 3:
            return round(float(np.median(consistent))), max(consistent) - min(consistent)
    raise RuntimeError("No repeatable test clicks were detected. Check the loopback or speaker-to-mic path.")


def measure_round_trip(open_stream, stop, rate, block_size, input_channels, *, browser_output=None):
    probe = probe_signal(rate)
    preroll_blocks = 8 if browser_output is not None else 4
    starts = [preroll_blocks * block_size + round(index * 0.42 * rate) for index in range(5)]
    length = starts[-1] + round(0.38 * rate)
    signal = np.zeros(length, dtype=np.float32)
    for start in starts:
        signal[start:start + len(probe)] = probe
    recorded = np.zeros((length, input_channels), dtype=np.float32)
    position = 0
    xrun = False
    finished = Event()

    def callback(indata, outdata, frames, time_info, status):
        nonlocal position, xrun
        outdata.fill(0)
        if stop.is_set() or position >= length:
            return
        end = min(position + frames, length)
        count = end - position
        outdata[:count] = signal[position:end, None]
        recorded[position:end] = indata[:count]
        if status and end > starts[0]:
            xrun = True
        position = end
        if end == length:
            finished.set()

    if browser_output is not None:
        stereo = np.empty((block_size, 2), dtype=np.float32)

        def input_callback(indata, frames, time_info, status):
            outdata = stereo[:frames]
            callback(indata, outdata, frames, time_info, status)
            browser_output(outdata)

        stream_callback = input_callback
    else:
        stream_callback = callback

    with open_stream(stream_callback) as stream:
        deadline = monotonic() + length / rate + 4
        while not finished.wait(0.1):
            if stop.is_set():
                return None
            if monotonic() >= deadline or not stream.active:
                raise RuntimeError("PortAudio stopped before the round-trip measurement finished.")
        io_latency = tuple(value * 1000 for value in np.atleast_1d(stream.latency))

    if xrun:
        raise RuntimeError("The audio stream reported an overrun or underrun. Measure again.")
    delay, spread = measure_recording(recorded, probe, starts, rate)
    return delay, spread, io_latency
