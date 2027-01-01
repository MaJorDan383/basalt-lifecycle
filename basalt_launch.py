"""Locate and launch the local Basalt-RTX40 CUDA server, hidden (no console flash).

Stdlib-only and importable by both the Hermes gateway half and the dashboard half.
Basalt is a portable prebuilt: bin/basalt.exe serve --config basalt_config.json.
The persisted config already points at the kept Unbound STQ-3.50 pack with
int8 KV / 262144 ctx / vision dynamic / spec16 / reserve300 / max-running 2 /
port 8080. Launch reads the config file, so edits apply at the next start.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_PORT = 8080
CONFIG_NAME = "basalt_config.json"
LOG_NAME = "_basalt_serve.log"

ENGINE_DIRS = (
    r"C:/Users/MaJor/Github/Basalt-RTX40",
    r"C:/Users/MaJor/Github/Basalt-4090",
    r"C:/Users/MaJor/Github/Basalt-Ada",
)
EXE_REL = ("bin/basalt.exe",)


def find_engine(explicit: str = ""):
    cands = []
    if explicit:
        cands.append(Path(explicit))
    env = os.environ.get("BASALT_HOME")
    if env:
        cands.append(Path(env))
    cands.extend(Path(x) for x in ENGINE_DIRS)
    for d in cands:
        try:
            d = d.expanduser().resolve()
        except Exception:
            continue
        if not d.is_dir():
            continue
        for rel in EXE_REL:
            exe = d / rel
            if exe.is_file():
                return d, exe
    return None, None


def models_dir(engine_dir) -> Path:
    return Path(engine_dir) / "models"


def hidden_popen_kwargs():
    kw = {}
    if os.name == "nt":
        # CREATE_NO_WINDOW only. strata-lifecycle notes DETACHED_PROCESS (0x8) is the
        # wrong flag for a GUI-spawned child; CREATE_NO_WINDOW suppresses the console.
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        kw["startupinfo"] = si
    return kw


def port_open(host="127.0.0.1", port=DEFAULT_PORT, timeout=0.6):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_health(client_mod, base, deadline=22.0, port=DEFAULT_PORT):
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        if port_open(port=port):
            h = client_mod.health(base, 1.0)
            if h is not None:
                return True, h
        time.sleep(0.7)
    return False, None


_LOCK_HOLDER_KEY = "_basalt_launch_lock_holder"
_lock_holder = sys.modules.setdefault(_LOCK_HOLDER_KEY, {})
_LAUNCH_LOCK = _lock_holder.setdefault("lock", threading.Lock())
_MARKER_NAME = "_basalt_launching"
_MARKER_STALE_S = 30.0


def _claim_marker(marker: Path) -> bool:
    """Claim the cross-process spawn marker with an atomic create.

    Two Python processes (gateway + dashboard host) can each call launch()
    before either has bound the port; the in-process lock can't see across
    processes, so the marker file is the second guard. Returns True if this
    caller owns the spawn; False if another process is mid-spawn (or a stale
    marker was just reclaimed by a racing caller).
    """
    def _try() -> bool:
        try:
            fd = os.open(str(marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - marker.stat().st_mtime > _MARKER_STALE_S:
                    marker.unlink()
                    return _try()
            except OSError:
                return False
            return False
        except OSError:
            return False
        try:
            os.write(fd, str(os.getpid()).encode())
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
        return True

    return _try()


def _release_marker(marker: Path) -> None:
    try:
        marker.unlink()
    except OSError:
        pass


def _stop_running(client_mod, base: str, port: int, timeout: float = 30.0) -> tuple[bool, object]:
    """Stop the Basalt process currently bound to ``port``.

    Returns ``(ok, pid)``: ``ok`` is True once the port is free again. Callers
    that must replace the server (config edits, releases) use this instead of
    launching over a live process.
    """
    try:
        client_mod.shutdown(base)
    except Exception:  # noqa: BLE001
        pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not port_open(port=port):
            return True, None
        time.sleep(0.5)
    return False, None


def launch(client_mod, model_path=None, base="http://127.0.0.1:8080", port=DEFAULT_PORT, force_restart=False):
    """Start basalt serve. Returns (ok, pid, message). Never raises.

    Serialized with a module lock: the pre_api_request hook can fire from
    several request threads at once, and two concurrent spawns would start
    duplicate basalt.exe processes (each grabbing VRAM). Holding the lock
    through the readiness wait lets a waiting caller see the first server.

    ``force_restart`` first stops any server already answering on ``port``, so
    the caller replaces the running process (config edits, releases) instead of
    settling on the old one. Without it an existing server is adopted
    ("already up"), which is the right default for ordinary auto-start.
    """
    try:
        with _LAUNCH_LOCK:
            if force_restart and port_open(port=port):
                ok, _pid = _stop_running(client_mod, base, port)
                if not ok:
                    return False, None, "existing Basalt did not stop for the restart"
            if port_open(port=port):
                # Something holds the port: wait briefly for /health before
                # deciding it isn't Basalt — a server mid-start would
                # otherwise get a duplicate spawn on the same port.
                ok, _h = wait_health(client_mod, base, 3.0, port=port)
                if ok:
                    return True, None, "already up"
            d, exe = find_engine()
            if exe is None:
                return False, None, "basalt.exe not found in known engine dirs"
            cfg = d / CONFIG_NAME
            if cfg.is_file():
                cmd = [str(exe), "serve", "--config", str(cfg)]
            elif model_path:
                cmd = [str(exe), "serve", str(model_path), "--alias", "glimmer", "--gpu", "0",
                       "--kv", "fp8", "--max-context", "262144", "--vision", "dynamic",
                       "--spec", "16", "--vram-reserve-mib", "256", "--port", str(port)]
            else:
                return False, None, "no basalt_config.json and no model path given"
            env = os.environ.copy()
            for k in ("PYTHONPATH", "PYTHONHOME"):
                env.pop(k, None)
            marker = d / _MARKER_NAME
            if not _claim_marker(marker):
                # Another process is mid-spawn; wait for its /health instead
                # of spawning a second basalt.exe on the same port.
                ok, _h = wait_health(client_mod, base, 22.0, port=port)
                return True, None, "already starting (other process)" if ok else "another process is starting Basalt"
            try:
                with open(d / LOG_NAME, "ab") as logf:
                    p = subprocess.Popen(
                        cmd, cwd=str(d), env=env, stdin=subprocess.DEVNULL,
                        stdout=logf, stderr=subprocess.STDOUT, **hidden_popen_kwargs()
                    )
                ok, _h = wait_health(client_mod, base, 22.0, port=port)
            finally:
                _release_marker(marker)
    except Exception as e:  # noqa: BLE001 - launcher must never break a turn
        return False, None, f"spawn failed: {e}"
    if ok:
        return True, p.pid, "started"
    return True, p.pid, "spawned; model still loading behind /health (see serve log)"
