"""Run stock SGLang Omni in the same Python environment as Magentaviz."""

from contextlib import contextmanager, suppress
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from ipaddress import ip_address
import json
import os
import signal
import socket
from ssl import SSLError
import subprocess
import sys
from time import monotonic, sleep
from urllib.parse import urlsplit, urlunsplit

MRT3_REPO = "google/magenta-realtime-3"


def music_server_url(value):
    value = value.strip()
    parts = urlsplit(value if "://" in value else f"//{value}")
    if not parts.hostname or parts.username is not None or parts.fragment:
        raise ValueError("Enter a music server hostname or a websocket URL.")
    scheme = {"http": "ws", "https": "wss"}.get(parts.scheme, parts.scheme)
    if not scheme:
        host = parts.hostname.lower().rstrip(".")
        try:
            loopback = ip_address(host).is_loopback
        except ValueError:
            loopback = host == "localhost" or host.endswith(".localhost")
        scheme = "ws" if parts.port == 80 or (loopback and parts.port != 443) else "wss"
    if scheme not in ("ws", "wss") or parts.port == 0:
        raise ValueError("Use a host, ws://, wss://, http://, or https://.")
    path = parts.path if parts.path not in ("", "/") else "/v1/realtime"
    return urlunsplit((scheme, parts.netloc, path, parts.query, ""))


def wait_for_backend(endpoint, process=None):
    timeout = 1800 if process is not None else 60
    server = urlsplit(endpoint)
    address = f"{server.scheme}://{server.netloc}{server.path}"
    path = server.path.rstrip("/") + "/capabilities"
    if server.query:
        path += "?" + server.query
    connection_type = HTTPSConnection if server.scheme == "wss" else HTTPConnection
    print(f"Waiting for MRT3 realtime readiness at {address}…", flush=True)
    start = last_report = monotonic()
    while True:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"SGLang Omni exited with status {process.returncode}. Check its output above.")
        connection = connection_type(server.hostname, server.port, timeout=2)
        try:
            connection.request("GET", path)
            with connection.getresponse() as response:
                if response.status == 200:
                    try:
                        capabilities = json.load(response)
                    except (ValueError, UnicodeError):
                        raise RuntimeError(f"Invalid realtime capabilities at {address}.") from None
                    sampling = capabilities.get("sampling_parameters") if isinstance(capabilities, dict) else None
                    if not isinstance(sampling, list) or "magenta_rt3" not in sampling:
                        raise RuntimeError(f"The server at {address} does not expose MRT3 realtime.")
                    print(f"MRT3 ready after {monotonic() - start:.1f} s.", flush=True)
                    return capabilities.get("model")
                if response.status != 503:
                    raise RuntimeError(f"MRT3 realtime readiness returned HTTP {response.status} at {address}.")
        except SSLError as exc:
            raise RuntimeError(f"TLS connection to {address} failed: {exc}") from exc
        except (OSError, HTTPException):
            pass
        finally:
            connection.close()

        now = monotonic()
        if now - start >= timeout:
            raise RuntimeError(f"MRT3 did not become ready at {address} within {timeout} s. "
                               "Check the SGLang Omni server logs.")
        if now - last_report >= 15:
            print(f"Still waiting for MRT3 ({now - start:.0f} s elapsed)…", flush=True)
            last_report = now
        sleep(0.25)


@contextmanager
def omni_backend(music_server, model_path):
    if music_server is not None:
        yield music_server, wait_for_backend(music_server)
        return

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    endpoint = music_server_url(f"127.0.0.1:{port}")
    process = subprocess.Popen([
        sys.executable, "-m", "sglang_omni.cli", "serve",
        "--model-path", model_path, "--variant", "session", "--enable-realtime",
        "--host", "127.0.0.1", "--port", str(port), "--max_sessions", "1",
    ], start_new_session=True)
    try:
        yield endpoint, wait_for_backend(endpoint, process)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
