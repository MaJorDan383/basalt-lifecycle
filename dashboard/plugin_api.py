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
    # Basalt's /v1/models is a PRESET CATALOG: it lists the configured model even
    # while the engine is stopped/asleep/unloaded (status.value="unloaded"). The
    # health `loaded`/`loading` booleans are the only authoritative VRAM-residency
    # signal; catalog ids must never be treated as loaded, and a loose substring
    # match against them must not mark a pack resident while idle.
    engine_loaded = bool(h.get("loaded"))
    engine_loading = bool(h.get("loading"))
    loaded_id = str(h.get("model") or "").strip()
    idset = {str(x).lower() for x in ids}
    if up and engine_loaded:
        loaded = [loaded_id] if loaded_id else list(ids)
    else:
        loaded = []
    for entry in disk:
        stem = entry["id"].lower()
        if not (up and engine_loaded):
            entry["resident"] = False
            continue
        # Weights are resident. This server runs a single pack/alias ("glimmer"),
        # so the sole on-disk model is the active one; for a multi-pack folder,
        # fall back to a family substring match against the authoritative id.
        if len(disk) == 1 or not loaded_id:
            entry["resident"] = True
        else:
            lid = loaded_id.lower()
            entry["resident"] = bool(stem in lid or lid in stem)
    return {
        "ok": True,
        "server_up": up,
        "base_url": _BASE,
        "loaded": loaded,
        "model": loaded[0] if loaded else "",
        "configured_model_id": (h.get("model") or "") if up else "",
        "engine_loading": engine_loading,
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


# ── picker selection watch (state.db) — proven Unsloth pattern ──────────────
#
# The Hermes picker writes a session's new model to state.db AT SELECTION TIME.
# The agent-half pre_api_request hook only fires on the first prompt, so a
# session-scoped picker pick is invisible until the user sends a message. A
# read-only state.db poll closes that gap: the instant a session's model changes
# to an id the Basalt provider serves, load it — no prompt required.
#
# Conservative by design:
#   * only CHANGES are reacted to — the first poll is a silent baseline, so
#     stale sessions never grab VRAM on dashboard boot;
#   * only ids the Basalt provider actually serves (providers.basalt.models) are
#     warmed, so a lookalike id on another provider never loads Basalt;
#   * already-resident / busy are respected via health + _BUSY.

import os as _os2

_PICKER_WATCH_S = 2.0
_picker_seen = {}
_picker_seen_lock = threading.Lock()
_picker_started = False
_picker_start_lock = threading.Lock()
_BASALT_SERVED_CACHE: tuple = (0.0, set())
_BASALT_SERVED_TTL = 15.0


def _hermes_home2():
    """This profile's Hermes home, resolved without trusting env first.

    The dashboard process may not carry HERMES_HOME; anchor on the plugin's own
    path (<home>/plugins/<id>) and the standard AppData location, like Unsloth.
    """
    env = str(_os2.environ.get("HERMES_HOME") or "").strip()
    cands = []
    if env:
        cands.append(Path(env))
    cands.append(_PLUGIN_DIR.parent.parent)
    cands.append(Path.home() / "AppData" / "Local" / "hermes")
    cands.append(Path.home() / ".hermes")
    for cand in cands:
        if (cand / "config.yaml").is_file():
            return cand
    return _PLUGIN_DIR.parent.parent


def _state_db_path2():
    return _hermes_home2() / "state.db"


def _read_session_models2():
    db = _state_db_path2()
    if not db.is_file():
        return None
    try:
        import sqlite3
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=1.0)
        try:
            rows = con.execute("SELECT id, model FROM sessions").fetchall()
        finally:
            con.close()
    except Exception:
        return None
    return {str(r[0]): str(r[1] or "") for r in rows if r and r[0]}


def _basalt_served_ids():
    """Model ids the Basalt provider currently serves (declared provider models)."""
    global _BASALT_SERVED_CACHE
    now = time.monotonic()
    if _BASALT_SERVED_CACHE[1] and (now - _BASALT_SERVED_CACHE[0]) < _BASALT_SERVED_TTL:
        return set(_BASALT_SERVED_CACHE[1])
    ids = set()
    try:
        import yaml
        cfg = yaml.safe_load((_hermes_home2() / "config.yaml").read_text(encoding="utf-8")) or {}
        prov = ((cfg.get("providers") or {}).get("basalt")) or {}
        models = prov.get("models")
        if isinstance(models, dict):
            ids.update(str(k).strip().lower() for k in models if str(k).strip())
        elif isinstance(models, list):
            ids.update(str(m).strip().lower() for m in models if str(m).strip())
        elif isinstance(models, str):
            ids.update(m.strip().lower() for m in models.split(",") if m.strip())
        if prov.get("model"):
            ids.add(str(prov["model"]).strip().lower())
    except Exception:
        pass
    _BASALT_SERVED_CACHE = (now, ids)
    return set(ids)


def _picker_tick2(seen, current, served):
    if current is None:
        return [], seen
    if not seen:
        return [], dict(current)  # baseline
    changed = [m for sid, m in current.items() if seen.get(sid) != m]
    if not served:
        return [], dict(current)
    targets = [m for m in changed if m and str(m).strip().lower() in served]
    return targets, dict(current)


def _warm_now2(model):
    try:
        if _BUSY.get("loading") or _WORKER_IN_FLIGHT:
            return
        c = client()
        h = c.health(_BASE) or {}
        if h.get("loaded") and str(h.get("model") or "").strip().lower() in (
            str(model).strip().lower(), ""
        ):
            return
        threading.Thread(target=_do_load, args=(model,), name="basalt-picker-warm", daemon=True).start()
    except Exception:
        pass


def _start_picker_watcher2():
    global _picker_started
    with _picker_start_lock:
        if _picker_started:
            return
        _picker_started = True

    def _loop():
        while True:
            try:
                current = _read_session_models2()
                served = _basalt_served_ids()
                with _picker_seen_lock:
                    targets, nxt = _picker_tick2(_picker_seen, current, served)
                    _picker_seen.clear()
                    _picker_seen.update(nxt)
                for m in targets:
                    _warm_now2(m)
                time.sleep(_PICKER_WATCH_S)
            except Exception:
                time.sleep(_PICKER_WATCH_S)

    try:
        threading.Thread(target=_loop, name="basalt-picker-watch", daemon=True).start()
    except Exception:
        with _picker_start_lock:
            _picker_started = False


_start_picker_watcher2()
