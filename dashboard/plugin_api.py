"""Basalt lifecycle dashboard API — mounted at /api/plugins/basalt-lifecycle/*.

The desktop chip (desktop/plugin.js) talks only to these routes via ctx.rest.
Stdlib-only control of the local Basalt-RTX40 CUDA server through its native
HTTP control plane. Sibling modules basalt_client.py / basalt_launch.py are
loaded fresh by path (the dashboard host may not import the plugin package).
"""
from __future__ import annotations

import importlib.util
import sys
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter

router = APIRouter()

_PLUGIN_DIR = Path(__file__).resolve().parent.parent
_BASE = "http://127.0.0.1:8080"

_BUSY_LOCK = threading.Lock()
_SETTINGS_LOCK = threading.Lock()
_BUSY: dict[str, Any] = {"loading": False, "phase": "", "target": "", "error": "", "since": 0.0}
_WORKER_IN_FLIGHT = False
_LAUNCHER = None
_CLIENT = None


def _module(filename: str):
    path = _PLUGIN_DIR / filename
    name = "basalt_lifecycle_dash_" + filename[:-3]
    spec = importlib.util.spec_from_loader(name, loader=None, origin=str(path))
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), mod.__dict__)
    return mod


def client():
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = _module("basalt_client.py")
    return _CLIENT


def launcher():
    global _LAUNCHER
    if _LAUNCHER is None:
        _LAUNCHER = _module("basalt_launch.py")
    return _LAUNCHER


def _set_busy(**fields):
    with _BUSY_LOCK:
        _BUSY.update(fields)
        if fields.get("loading") and not _BUSY.get("since"):
            _BUSY["since"] = time.time()
        if fields.get("loading") is False:
            _BUSY.update({"phase": "", "target": "", "since": 0.0})


def _busy_snapshot():
    with _BUSY_LOCK:
        return dict(_BUSY)


# ── background workers (Basalt loads/unloads take seconds-to-minutes) ──

def _do_load(model: str):
    c = client()
    ln = launcher()
    _set_busy(loading=True, phase="starting", target=model, error="")
    try:
        if not c.is_up(_BASE):
            _set_busy(phase="starting-engine")
            ok, _pid, msg = ln.launch(c, model_path=None, base=_BASE)
            if not ok:
                raise RuntimeError(msg or "engine start failed")
        _set_busy(phase="loading")
        try:
            c.load_model(_BASE, model)
        except Exception:
            pass  # server auto-loads its configured pack; /v1/load is best-effort
        deadline = time.time() + 180
        while time.time() < deadline:
            h = c.health(_BASE) or {}
            if h.get("loaded"):
                break
            time.sleep(2)
        c.write_runtime(_PLUGIN_DIR, {"last_load_at": time.time(), "model": model})
    except Exception as e:  # noqa: BLE001 - report to chip, never raise in worker
        _set_busy(error=str(e)[:300], phase="error")
    finally:
        _set_busy(loading=False, phase="", target="")


def _do_unload(model: str):
    c = client()
    _set_busy(loading=True, phase="unloading", target=model, error="")
    try:
        st, j = c.unload_model(_BASE, model)
        for _ in range(12):  # Basalt external-GPU drain: {"unload":"busy"} -> retry
            if isinstance(j, dict) and j.get("unload") == "busy":
                time.sleep(3)
                st, j = c.unload_model(_BASE, model)
                continue
            break
        if st == 0:
            raise RuntimeError((j or {}).get("error", "unload failed"))
        c.write_runtime(_PLUGIN_DIR, {"last_unload_at": time.time(), "model": ""})
    except Exception as e:  # noqa: BLE001
        _set_busy(error=str(e)[:300], phase="error")
    finally:
        _set_busy(loading=False, phase="", target="")


# ── idle auto-sleep watcher (engine-observed activity; Basalt /sleep + /wake) ──

def _idle_watch():
    c = client()
    last_active = time.monotonic()
    asleep = False
    while True:
        time.sleep(30)
        try:
            s = c.load_settings(_PLUGIN_DIR)
            mins = s.get("idle_minutes", 15)
            if not mins or mins <= 0:
                continue
            h = c.health(_BASE, 1.0)
            if not h or not h.get("loaded"):
                asleep = False
                continue
            active = False
            try:
                mt = c.metrics(_BASE)
                if isinstance(mt.get("tps"), (int, float)) and mt["tps"] > 0.5:
                    active = True
            except Exception:  # noqa: BLE001
                active = False
            now = time.monotonic()
            if active:
                last_active = now
                asleep = False
            elif not asleep and now - last_active > mins * 60:
                c.sleep_model(_BASE)
                asleep = True
                last_active = now
        except Exception:  # noqa: BLE001 - watcher must never die
            time.sleep(5)


threading.Thread(target=_idle_watch, name="basalt-idle-watch", daemon=True).start()


# ── routes ──

@router.get("/status")
def status():
    c = client()
    s = c.load_settings(_PLUGIN_DIR)
    h = c.health(_BASE) or {}
    up = bool(h)
    ids = c.list_models(_BASE) if up else []
    tps = None
    try:
        tps = (c.metrics(_BASE) or {}).get("tps")
    except Exception:  # noqa: BLE001
        tps = None
    disk = []
    try:
        d, _exe = launcher().find_engine()
        mdir = launcher().models_dir(d) if d else None
        disk = c.scan_models(mdir) if mdir else []
    except Exception:  # noqa: BLE001
        disk = []
    idset = {str(x).lower() for x in ids}
    stem_to_id = {Path(x).stem.lower(): x for x in ids}
    for entry in disk:
        stem = entry["id"].lower()
        entry["resident"] = (
            stem in idset
            or any(s and (s == stem or s.endswith("/" + stem) or stem in s or s in stem) for s in idset)
            or (up and bool(h.get("loaded")) and len(disk) == 1)
        )
    loaded = [h.get("model")] if up and h.get("loaded") and h.get("model") else list(ids)
    return {
        "ok": True,
        "server_up": up,
        "base_url": _BASE,
        "loaded": loaded,
        "model": loaded[0] if loaded else (h.get("model") or ""),
        "models": disk,
        "served_ids": ids,
        "tps": tps,
        "busy": _busy_snapshot(),
        "default_model": s.get("default_model") or (disk[0]["id"] if disk else ""),
        "configured_model": s.get("default_model", ""),
        "autostart": s.get("autostart", True),
        "unload_on_switch": s.get("unload_on_switch", True),
        "idle_minutes": s.get("idle_minutes", 15),
        "can_unload": up and bool(loaded),
        "health": {k: h.get(k) for k in ("loaded", "loading", "percent", "message", "images", "max_context")},
    }


@router.post("/load")
def load(body: dict = None):
    global _WORKER_IN_FLIGHT
    model = (body or {}).get("model", "")
    if _BUSY.get("loading") or _WORKER_IN_FLIGHT:
        return {"ok": False, "error": "a load/unload is already running"}
    _WORKER_IN_FLIGHT = True

    def _run():
        global _WORKER_IN_FLIGHT
        try:
            _do_load(model)
        finally:
            _WORKER_IN_FLIGHT = False

    threading.Thread(target=_run, name="basalt-load", daemon=True).start()
    return {"ok": True, "accepted": True}


@router.post("/unload")
def unload(body: dict = None):
    global _WORKER_IN_FLIGHT
    model = (body or {}).get("model", "")
    if _BUSY.get("loading") or _WORKER_IN_FLIGHT:
        return {"ok": False, "error": "a load/unload is already running"}
    _WORKER_IN_FLIGHT = True

    def _run():
        global _WORKER_IN_FLIGHT
        try:
            _do_unload(model)
        finally:
            _WORKER_IN_FLIGHT = False

    threading.Thread(target=_run, name="basalt-unload", daemon=True).start()
    return {"ok": True, "accepted": True}


@router.post("/settings")
def settings(body: dict = None):
    patch = {k: v for k, v in (body or {}).items()
             if k in ("autostart", "unload_on_switch", "idle_minutes", "sync_models", "default_model")}
    s = client.save_settings(_PLUGIN_DIR, patch)
    return {"ok": True, "settings": s}
