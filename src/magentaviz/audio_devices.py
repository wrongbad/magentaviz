"""Describe PortAudio devices for the local control panel."""


def scan_devices():
    try:
        import sounddevice as sd
    except OSError as exc:
        return [], str(exc)

    try:
        host_apis = sd.query_hostapis()
        return [
            {
                "id": index,
                "name": device["name"],
                "host": host_apis[device["hostapi"]]["name"],
                "input": device["max_input_channels"] > 0,
                "output": device["max_output_channels"] > 0,
            }
            for index, device in enumerate(sd.query_devices())
        ], ""
    except sd.PortAudioError as exc:
        return [], str(exc)


def device_identity(device):
    return {"name": device["name"], "host": device["host"]}
