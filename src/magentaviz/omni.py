"""Run stock SGLang Omni in the same Python environment as Magentaviz."""

from contextlib import contextmanager, suppress
from http.client import HTTPConnection, HTTPException
import json
import os
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep

MRT3_REPO = "google/magenta-realtime-3"


def wait_for_backend(port, process=None):
    timeout = 1800 if process is not None else 60
    print(f"Waiting for MRT3 realtime readiness on port {port}…", flush=True)
    start = last_report = monotonic()
    while True:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"SGLang Omni exited with status {process.returncode}. Check its output above.")
        connection = HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            connection.request("GET", "/v1/realtime/capabilities")
            with connection.getresponse() as response:
                if response.status == 200:
                    try:
                        capabilities = json.load(response)
                    except (ValueError, UnicodeError):
                        raise RuntimeError(f"Invalid realtime capabilities on port {port}.") from None
                    sampling = capabilities.get("sampling_parameters") if isinstance(capabilities, dict) else None
                    if not isinstance(sampling, list) or "magenta_rt3" not in sampling:
                        raise RuntimeError(f"The server on port {port} does not expose MRT3 realtime.")
                    print(f"MRT3 ready after {monotonic() - start:.1f} s.", flush=True)
                    return capabilities.get("model")
                if response.status != 503:
                    raise RuntimeError(f"MRT3 realtime readiness returned HTTP {response.status} on port {port}.")
        except (OSError, HTTPException):
            pass
        finally:
            connection.close()

        now = monotonic()
        if now - start >= timeout:
            raise RuntimeError(f"MRT3 did not become ready on port {port} within {timeout} s. "
                               "Check the SGLang Omni server logs.")
        if now - last_report >= 15:
            print(f"Still waiting for MRT3 ({now - start:.0f} s elapsed)…", flush=True)
            last_report = now
        sleep(0.25)


@contextmanager
def omni_backend(existing_port, model_path):
    if existing_port is not None:
        yield existing_port, wait_for_backend(existing_port)
        return

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    process = subprocess.Popen([
        sys.executable, "-m", "sglang_omni.cli", "serve",
        "--model-path", model_path, "--variant", "session", "--enable-realtime",
        "--host", "127.0.0.1", "--port", str(port), "--max_sessions", "1",
    ], start_new_session=True)
    try:
        yield port, wait_for_backend(port, process)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
