"""Basalt lifecycle dashboard API — mounted at /api/plugins/basalt-lifecycle/*.

The desktop chip (desktop/plugin.js) talks only to these routes via ctx.rest.
Stdlib-only control of the local Basalt-RTX40 CUDA server through its native
HTTP control plane. Sibling modules basalt_client.py / basalt_launch.py are
loaded by path and cached in sys.modules (the dashboard host may not import
the plugin package).
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import APIRouter

router = APIRouter()

_PLUGIN_DIR = Path(__file__).resolve().parent.parent
_BASE = "http://127.0.0.1:8080"

_BUSY_LOCK = threading.Lock()
_SETTINGS_LOCK = threading.Lock()
_WORKER_LOCK = threading.Lock()
_BUSY: dict[str, Any] = {"loading": False, "phase": "", "target": "", "error": "", "since": 0.0}
_WORKER_IN_FLIGHT = False
_LAUNCHER = None
_CLIENT = None


def _module(filename: str):
    path = _PLUGIN_DIR / filename
    name = "basalt_lifecycle_dash_" + filename[:-3]
    cached = sys.modules.get(name)
    if cached is not None and getattr(cached, "__file__", "") == str(path):
        return cached
    try:
        spec = importlib.util.spec_from_loader(name, loader=None, origin=str(path))
        mod = importlib.util.module_from_spec(spec)
        mod.__file__ = str(path)
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), mod.__dict__)
    except Exception:  # noqa: BLE001
        return None
    # Cache only after a successful exec: a failed first load must not pin a
    # half-initialized module for the rest of the process.
    sys.modules[name] = mod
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
            # Keep a failed worker's error visible: the chip shows the error
            # note only while phase == "error", and clearing phase here erased
            # it the instant the worker finished.
            keep_err = bool(str(_BUSY.get("error") or "").strip())
            _BUSY.update({
                "phase": "error" if keep_err else "",
                "target": "", "since": 0.0,
            })


def _claim_worker() -> bool:
    """Atomically claim the single background worker slot.

    /load, /unload, /config and the picker-warm watcher all check-and-set
    _WORKER_IN_FLIGHT; doing that unlocked let two concurrent requests both
    pass the check and spawn overlapping workers (double restart / lost load).
    """
    global _WORKER_IN_FLIGHT
    with _WORKER_LOCK:
        if _BUSY.get("loading") or _WORKER_IN_FLIGHT:
            return False
        _WORKER_IN_FLIGHT = True
        return True


def _release_worker():
    global _WORKER_IN_FLIGHT
    with _WORKER_LOCK:
        _WORKER_IN_FLIGHT = False


def _spawn_worker(fn, name):
    """Run fn on a daemon thread and always release the worker claim after."""
    def _run():
        try:
            fn()
        finally:
            _release_worker()
    try:
        threading.Thread(target=_run, name=name, daemon=True).start()
    except Exception:
        _release_worker()
        raise


def _busy_snapshot():
    with _BUSY_LOCK:
        return dict(_BUSY)


# ── engine config (kv / max-context) — written to basalt_config.json ──
# Basalt reads its config only at server start ("when it takes effect: at the
# server's next start"), and /v1/load takes only a model name. So the chip edits
# basalt_config.json and restarts the server for kv / context changes.

_ENGINE_CONFIG_NAME = "basalt_config.json"
_CONTEXT_OPTIONS = [65536, 131072, 262144, 524288]
_KV_ORDER = ["int8", "nvfp4", "fp8", "fp16"]
_SLOT_OPTIONS = [1, 2, 3, 4]                        # config "max-running"; engine allows 1..64
_SPEC_OPTIONS = [0, 16]                             # config "spec"; pack range 0..16, 16 fastest measured (173 tok/s vs 66.5 off)
_VISION_OPTIONS = ["dynamic", "off"]             # --vision modes (cpu + GPU-number modes omitted)


def _engine_executable_found():
    try:
        _d, exe = launcher().find_engine()
        return bool(exe and Path(exe).is_file())
    except Exception:
        return False


def _engine_config_path():
    try:
        d, _exe = launcher().find_engine()
        if d:
            return Path(d) / _ENGINE_CONFIG_NAME
    except Exception:  # noqa: BLE001
        pass
    return None


def _read_engine_config():
    p = _engine_config_path()
    if not p or not p.is_file():
        return None, p
    try:
        return json.loads(p.read_text(encoding="utf-8")), p
    except Exception:  # noqa: BLE001
        return None, p


def _model_entry(cfg):
    models = cfg.get("models") if isinstance(cfg, dict) else None
    if isinstance(models, list):
        for m in models:
            if isinstance(m, dict):
                return m
    return None


_EC_CACHE = {"at": 0.0, "value": None}
_EC_CACHE_TTL = 4.0


def _engine_config_summary(c, up=None):
    """Current kv / max-context (config file) + what the live model supports.

    Cached for a few seconds: /status polls every 3s and the summary hits
    /v1/models, /props and /metrics. A 4s TTL keeps the chip fresh after
    actions without tripling the local request load.
    """
    now = time.monotonic()
    if _EC_CACHE["value"] is not None and (now - _EC_CACHE["at"]) < _EC_CACHE_TTL:
        return dict(_EC_CACHE["value"])
    out = _engine_config_summary_fresh(c, up)
    _EC_CACHE["at"] = now
    _EC_CACHE["value"] = out
    return dict(out)


def _engine_config_summary_fresh(c, up=None):
    if up is None:
        try:
            up = c.is_up(_BASE)
        except Exception:  # noqa: BLE001
            up = False
    cfg, p = _read_engine_config()
    out = {
        "path": str(p) if p else "",
        "kv": "",
        "max_context": None,
        "slots": 1,
        "slot_options": list(_SLOT_OPTIONS),
        "spec": None,
        "spec_options": list(_SPEC_OPTIONS),
        "vision": "",
        "vision_options": list(_VISION_OPTIONS),
        "kv_supported": [],
        "kv_choices": [],
        "kv_default": "",
        "context_options": list(_CONTEXT_OPTIONS),
        "live_kv": "",
        "live_max_context": None,
        "live_slots": None,
        "restart_required": False,
    }
    entry = _model_entry(cfg)
    if isinstance(entry, dict):
        out["kv"] = str(entry.get("kv") or "").lower()
        out["vision"] = str(entry.get("vision") or "").lower()
        try:
            out["max_context"] = int(entry.get("max-context"))
        except Exception:  # noqa: BLE001
            out["max_context"] = None
        try:
            out["slots"] = int(entry.get("max-running") or 1)
        except Exception:  # noqa: BLE001
            out["slots"] = 1
        try:
            out["spec"] = int(entry.get("spec"))
        except Exception:  # noqa: BLE001
            out["spec"] = None
    try:
        if up:
            info = c.models_info(_BASE)
            m = info[0] if info else None
            if isinstance(m, dict):
                kvi = m.get("kv") if isinstance(m.get("kv"), dict) else {}
                sup = [str(x).lower() for x in (kvi.get("supported") or []) if str(x).strip()]
                out["kv_supported"] = sup
                out["kv_default"] = str(kvi.get("default") or "").lower()
                ctx = m.get("context_length")
                if isinstance(ctx, (int, float)):
                    out["live_max_context"] = int(ctx)
                bas = m.get("basalt") if isinstance(m.get("basalt"), dict) else {}
                live_kv = str(bas.get("kv") or "").lower()
                out["live_kv"] = live_kv
                if out["kv"] and live_kv and out["kv"] != live_kv:
                    out["restart_required"] = True
                if out["max_context"] and isinstance(ctx, (int, float)) and int(ctx) != out["max_context"]:
                    out["restart_required"] = True
                try:
                    pr = c.props(_BASE)
                    ts = pr.get("total_slots")
                    if isinstance(ts, (int, float)):
                        out["live_slots"] = int(ts)
                        # Only flag a restart when a config entry exists to
                        # compare against — the default of 1 (no config) must
                        # not imply a pending restart.
                        if isinstance(entry, dict) and out["slots"] != int(ts):
                            out["restart_required"] = True
                except Exception:  # noqa: BLE001
                    pass
                # Live spec (engine.metrics) vs config: a spec edit is
                # otherwise invisible until the next restart.
                try:
                    st, mj = c._req(f"{_BASE}/metrics", "GET", None, 4.0)
                    live_spec = (mj.get("engine") or {}).get("spec") if st == 200 else None
                    if isinstance(live_spec, (int, float)) and isinstance(entry, dict):
                        try:
                            cur_spec = int(entry.get("spec"))
                        except Exception:  # noqa: BLE001
                            cur_spec = None
                        if cur_spec is not None and int(live_spec) != cur_spec:
                            out["restart_required"] = True
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass
    if not out["kv_supported"]:
        out["kv_supported"] = ["fp16", "fp8", "int8", "nvfp4"]
    # chooser order: int8 <-> nvfp4 first, then the rest of what the model supports
    sup = out["kv_supported"]
    ordered = [k for k in _KV_ORDER if k in sup]
    ordered += [k for k in sup if k not in ordered]
    out["kv_choices"] = ordered
    return out


def _do_restart(model: str = "", was_loaded: bool = False):
    """Stop the server, start it again with the edited config, and reload the
    model only if it was resident before the restart. An unloaded model must
    stay unloaded — config edits don't grab VRAM that wasn't in use."""
    model = _alias_for(model)
    c = client()
    ln = launcher()
    _set_busy(loading=True, phase="stopping", target=model, error="")
    try:
        if c.is_up(_BASE):
            try:
                c.shutdown(_BASE)
            except Exception:  # noqa: BLE001
                pass
            deadline = time.time() + 30
            while time.time() < deadline:
                if not c.is_up(_BASE):
                    break
                time.sleep(0.5)
            if c.is_up(_BASE):
                raise RuntimeError("Basalt did not stop for the restart")
        _set_busy(loading=True, phase="starting", target=model, error="")
        ok, _pid, msg = ln.launch(c, model_path=None, base=_BASE, force_restart=True)
        if not ok:
            raise RuntimeError(msg or "engine start failed")
        # launch() can return before /health answers (22s wait); wait for the
        # server before deciding anything about the model.
        deadline = time.time() + 30
        while time.time() < deadline and not c.is_up(_BASE):
            time.sleep(0.5)
        if not c.is_up(_BASE):
            raise RuntimeError("Basalt did not answer /health after restart")
        if not was_loaded:
            # The model wasn't resident before this restart: leave it asleep.
            # No /v1/load, no 300s wait — config only takes effect on start.
            _set_busy(loading=True, phase="idle", target="", error="")
            c.write_runtime(_PLUGIN_DIR, {"last_restart_at": time.time()})
            return
        if not model:
            # _read_engine_config returns (cfg, path); _model_entry wants cfg.
            cfg, _p = _read_engine_config()
            entry = _model_entry(cfg)
            if isinstance(entry, dict):
                model = str(entry.get("alias") or "").strip()
        _set_busy(loading=True, phase="loading", target=model, error="")
        deadline = time.time() + 300
        last_load = 0.0
        loaded = False
        while time.time() < deadline:
            if model and time.time() - last_load >= 10:
                try:
                    c.load_model(_BASE, model)
                except Exception:  # noqa: BLE001
                    pass
                last_load = time.time()
            h = c.health(_BASE) or {}
            if h.get("loaded"):
                loaded = True
                break
            time.sleep(2)
        if not loaded:
            raise RuntimeError("model did not load after restart")
        c.write_runtime(_PLUGIN_DIR, {"last_restart_at": time.time()})
    except Exception as e:  # noqa: BLE001
        _set_busy(error=str(e)[:300], phase="error")
    finally:
        _set_busy(loading=False, phase="", target="")


# ── background workers (Basalt loads/unloads take seconds-to-minutes) ──

def _alias_for(model: str) -> str:
    """Map a requested model id/stem to its configured Basalt alias."""
    try:
        cfg, _p = _read_engine_config()
    except Exception:  # noqa: BLE001
        return model
    models = cfg.get("models") if isinstance(cfg, dict) else None
    if not isinstance(models, list):
        return model
    want = str(model or "").strip().lower()
    want_stem = Path(want).stem
    for entry in models:
        if not isinstance(entry, dict):
            continue
        alias = str(entry.get("alias") or "").strip()
        stem = Path(str(entry.get("model") or "")).stem
        if alias and (want == alias.lower() or want == (stem.lower() if stem else "") or (want_stem and want_stem == stem.lower())):
            return alias
    return model

def _do_load(model: str):
    model = _alias_for(model)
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
        deadline = time.time() + 300
        last_load = 0.0
        failures = 0
        while time.time() < deadline:
            # Health first: if the target is already resident (selected from
            # another session), don't issue a redundant /v1/load that could
            # swap the model out from under an in-flight request.
            try:
                h = c.health(_BASE) or {}
            except Exception:  # noqa: BLE001
                h = {}
            if h.get("loaded"):
                resident = str(h.get("model") or "").strip().lower()
                want = str(model or "").strip().lower()
                if not want or not resident or resident == want or resident in want or want in resident:
                    loaded = True
                    break
            if h.get("loading"):
                # A load is already running; don't stack another /v1/load.
                time.sleep(2)
                continue
            if time.time() - last_load >= 10:
                try:
                    st, payload = c.load_model(_BASE, model)
                    if st >= 400:
                        failures += 1
                        err = ""
                        if isinstance(payload, dict):
                            e = payload.get("error")
                            err = str(e.get("message") if isinstance(e, dict) else e or "")
                        if failures >= 2:
                            raise RuntimeError(err or f"load failed (HTTP {st})")
                    else:
                        failures = 0
                except RuntimeError:
                    raise
                except Exception:  # noqa: BLE001
                    pass  # server auto-loads its configured pack; /v1/load is best-effort
                last_load = time.time()
            time.sleep(2)
        if not loaded:
            raise RuntimeError("model did not load")
        c.write_runtime(_PLUGIN_DIR, {"last_load_at": time.time(), "model": model})
    except Exception as e:  # noqa: BLE001 - report to chip, never raise in worker
        _set_busy(error=str(e)[:300], phase="error")
    finally:
        _set_busy(loading=False, phase="", target="")


def _do_unload(model: str):
    model = _alias_for(model)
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

def _slots_busy(c) -> bool:
    """True while any Basalt slot is mid-request. /slots is the live signal:
    `is_processing`, a non-idle `state`, or a current `tok_s` rate. /metrics
    figures are history/best, so they must not count as activity."""
    try:
        sl = c.slots(_BASE)
    except Exception:  # noqa: BLE001
        sl = []
    if isinstance(sl, list) and sl:
        for s in sl:
            if not isinstance(s, dict):
                continue
            if s.get("is_processing"):
                return True
            state = str(s.get("state") or "").strip().lower()
            if state and state not in ("idle", "paused"):
                return True
            try:
                if float(s.get("tok_s") or 0) > 0.5:
                    return True
            except Exception:  # noqa: BLE001
                pass
        return False
    # No slot list (server down / older build): fall back to the current rate.
    try:
        mt = c.metrics(_BASE)
        return isinstance(mt.get("tps"), (int, float)) and mt["tps"] > 0.5
    except Exception:  # noqa: BLE001
        return False


def _idle_watch():
    try:
        c = client()
    except Exception:  # noqa: BLE001 - nothing to watch without the client
        return
    last_active = time.monotonic()
    asleep = False
    while True:
        time.sleep(30)
        try:
            s = c.load_settings(_PLUGIN_DIR)
            try:
                mins = int(s.get("idle_minutes", 15))
            except Exception:  # noqa: BLE001 - bad override value (e.g. "15")
                mins = 15
            if not mins or mins <= 0:
                asleep = False
                continue
            h = c.health(_BASE, 1.0)
            if not h or not h.get("loaded"):
                # Nothing resident: clear the latch and restart the idle
                # clock so a later wake gets a full idle window.
                asleep = False
                last_active = time.monotonic()
                continue
            now = time.monotonic()
            if _slots_busy(c):
                last_active = now
                asleep = False
            elif not asleep and now - last_active > mins * 60:
                # Idle-sleep the loaded model by alias: VRAM freed, and the
                # next request wakes it (no /wake needed). On Windows the
                # driver checkpoint is Linux-only, so /sleep answers
                # "unsupported" and the server's Windows fallback is an
                # unload — the next request swaps the model back in.
                alias = str(h.get("model") or "").strip()
                if not alias:
                    # sleep_model with an empty body is sleep_control (holds
                    # every model until POST /wake, which nothing here sends).
                    last_active = now
                    continue
                _st, sj = c.sleep_model(_BASE, alias)
                if isinstance(sj, dict) and sj.get("status") == "unsupported":
                    c.unload_model(_BASE, alias)
                asleep = True
                last_active = now
        except Exception:  # noqa: BLE001 - watcher must never die
            time.sleep(5)


threading.Thread(target=_idle_watch, name="basalt-idle-watch", daemon=True).start()


# ── routes ──

@router.get("/status")
def status():
    c = client()
    if c is None:
        return {"ok": True, "server_up": False, "base_url": _BASE, "loaded": [],
                "model": "", "configured_model_id": "", "engine_loading": False,
                "models": [], "served_ids": [], "tps": None, "prefill_tps": None,
                "tps_phase": None, "busy": _busy_snapshot(),
                "default_model": "", "configured_model": "", "autostart": True,
                "unload_on_switch": True, "idle_minutes": 15, "can_unload": False,
                "health": {}, "engine_config": {}}
    s = c.load_settings(_PLUGIN_DIR)
    h = c.health(_BASE) or {}
    up = bool(h)
    ids = c.list_models(_BASE) if up else []
    tps = None
    prefill_tps = None
    tps_phase = None
    try:
        mt = c.metrics(_BASE) or {}
        tps = mt.get("tps")
        prefill_tps = mt.get("prefill_tps")
        tps_phase = mt.get("phase")
    except Exception:  # noqa: BLE001
        pass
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
    if up and engine_loaded:
        # health.model is the authoritative resident id; only fall back to
        # the catalog when it is the sole entry (never mark every catalog
        # id resident just because health omitted the name).
        if loaded_id:
            loaded = [loaded_id]
        elif len(ids) == 1:
            loaded = list(ids)
        else:
            loaded = []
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
        "prefill_tps": prefill_tps,
        "tps_phase": tps_phase,
        "busy": _busy_snapshot(),
        "default_model": s.get("default_model") or (disk[0]["id"] if disk else ""),
        "configured_model": s.get("default_model", ""),
        "autostart": s.get("autostart", True),
        "unload_on_switch": s.get("unload_on_switch", True),
        "idle_minutes": s.get("idle_minutes", 15),
        "can_unload": up and bool(loaded),
        "health": {k: h.get(k) for k in ("loaded", "loading", "percent", "message", "images", "max_context")},
        "engine_config": _engine_config_summary(c, up),
    }


@router.post("/load")
def load(body: dict = None):
    model = (body or {}).get("model", "")
    if client() is None or launcher() is None:
        return {"ok": False, "error": "control modules failed to load"}
    if not _claim_worker():
        return {"ok": False, "error": "a load/unload is already running"}
    _spawn_worker(lambda: _do_load(model), "basalt-load")
    return {"ok": True, "accepted": True}


@router.post("/unload")
def unload(body: dict = None):
    model = (body or {}).get("model", "")
    if client() is None:
        return {"ok": False, "error": "control modules failed to load"}
    if not _claim_worker():
        return {"ok": False, "error": "a load/unload is already running"}
    _spawn_worker(lambda: _do_unload(model), "basalt-unload")
    return {"ok": True, "accepted": True}


@router.post("/settings")
def settings(body: dict = None):
    body = body or {}
    patch = {k: v for k, v in body.items()
             if k in ("autostart", "unload_on_switch", "idle_minutes", "sync_models", "default_model")}
    for k in ("autostart", "unload_on_switch", "sync_models"):
        if k in patch and not isinstance(patch[k], bool):
            return {"ok": False, "error": f"{k} must be a boolean"}
    if "idle_minutes" in patch:
        try:
            patch["idle_minutes"] = int(patch["idle_minutes"])
        except Exception:  # noqa: BLE001
            return {"ok": False, "error": "idle_minutes must be an integer"}
        if not (0 <= patch["idle_minutes"] <= 120):
            return {"ok": False, "error": "idle_minutes must be 0..120"}
    with _SETTINGS_LOCK:
        s = client().save_settings(_PLUGIN_DIR, patch)
    return {"ok": True, "settings": s}


@router.get("/config")
def get_engine_config():
    return {"ok": True, "engine_config": _engine_config_summary(client())}


@router.post("/config")
def set_engine_config(body: dict = None):
    """Set kv / max-context in basalt_config.json, then restart the server.

    Basalt reads its config only at start, so a change takes effect by stopping
    the server and starting it again with the edited file (and reloading the
    previously loaded model). A write that doesn't change anything is a no-op.
    """
    body = body or {}
    c = client()
    summary = _engine_config_summary(c)
    kv = body.get("kv")
    max_ctx = body.get("max_context")
    slots = body.get("slots")
    spec = body.get("spec")
    vision = body.get("vision")
    if kv is not None:
        kv = str(kv).strip().lower()
        allowed = summary.get("kv_supported") or []
        if kv not in allowed:
            return {"ok": False,
                    "error": f"kv '{kv}' not supported (supported: {', '.join(allowed)})"}
    if max_ctx is not None:
        try:
            max_ctx = int(max_ctx)
        except Exception:  # noqa: BLE001
            return {"ok": False, "error": "max_context must be an integer"}
        if not (1024 <= max_ctx <= 1048576):
            return {"ok": False, "error": "max_context must be 1024..1048576"}
    if slots is not None:
        try:
            slots = int(slots)
        except Exception:  # noqa: BLE001
            return {"ok": False, "error": "slots must be an integer"}
        if slots not in _SLOT_OPTIONS:
            return {"ok": False, "error": f"slots must be one of {', '.join(str(x) for x in _SLOT_OPTIONS)}"}
    if spec is not None:
        try:
            spec = int(spec)
        except Exception:  # noqa: BLE001
            return {"ok": False, "error": "spec must be an integer"}
        if spec not in _SPEC_OPTIONS:
            return {"ok": False, "error": f"spec must be one of {', '.join(str(x) for x in _SPEC_OPTIONS)}"}
    if vision is not None:
        vision = str(vision).strip().lower()
        if vision not in _VISION_OPTIONS:
            return {"ok": False, "error": f"vision must be one of {', '.join(_VISION_OPTIONS)}"}
    with _SETTINGS_LOCK:
        cfg, path = _read_engine_config()
        entry = _model_entry(cfg)
        if not isinstance(entry, dict) or not path:
            return {"ok": False, "error": "basalt_config.json not found beside basalt.exe"}
        changed = False
        if kv is not None and str(entry.get("kv") or "").lower() != kv:
            entry["kv"] = kv
            changed = True
        if max_ctx is not None and entry.get("max-context") != max_ctx:
            entry["max-context"] = max_ctx
            changed = True
        if slots is not None:
            try:
                cur_slots = int(entry.get("max-running") or 1)
            except Exception:  # noqa: BLE001 - non-numeric max-running in the file
                cur_slots = 1
            if cur_slots != slots:
                entry["max-running"] = slots
                changed = True
        if spec is not None:
            try:
                cur_spec = int(entry.get("spec"))
            except Exception:  # noqa: BLE001
                cur_spec = None
            if cur_spec != spec:
                entry["spec"] = spec
                changed = True
        if vision is not None and str(entry.get("vision") or "").lower() != vision:
            entry["vision"] = vision
            changed = True
        if not changed:
            return {"ok": True, "changed": False, "restart": False, "engine_config": summary}
        try:
            try:
                prev = path.with_name(path.stem + ".prev.json")
                prev.write_bytes(path.read_bytes())
            except Exception:  # noqa: BLE001
                pass
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, path)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"could not write config: {e}"}
    # The config file changed: drop the cached summary so the next poll
    # compares the new file against the still-running server immediately.
    _EC_CACHE["value"] = None
    if not _claim_worker():
        return {"ok": True, "changed": True, "restart": False, "saved_only": True,
                "message": "saved; applies at next restart"}
    # Capture residency BEFORE the shutdown: health.loaded is the authoritative
    # VRAM signal. An unloaded model must stay unloaded after the restart.
    was_loaded = False
    model_name = ""
    try:
        h = c.health(_BASE) or {}
        was_loaded = bool(h.get("loaded"))
        model_name = str(h.get("model") or "")
    except Exception:  # noqa: BLE001
        pass
    _spawn_worker(
        lambda: _do_restart(model_name, was_loaded=was_loaded),
        "basalt-restart",
    )
    return {"ok": True, "changed": True, "restart": True}


# ── update check: Basalt fork (GitHub releases) + model in use (pack on disk) ──

_GH_LATEST = "https://api.github.com/repos/FahadAlAlawi/basalt-RTX40/releases/latest"


def _version_key(tag: str):
    """'Basalt-RTX40-v0.3.20' -> (0, 3, 20); unparseable -> () (never > anything)."""
    m = re.search(r"v(\d+)(?:\.(\d+))?(?:\.(\d+))?", str(tag or ""))
    if not m:
        return ()
    return tuple(int(x or 0) for x in m.groups())


def _check_updates():
    c = client()
    out: dict[str, Any] = {"ok": True, "engine": {}, "model": {}}
    # Engine: current from /metrics.engine.engine, latest from GitHub.
    current = ""
    try:
        st, mj = c._req(f"{_BASE}/metrics", "GET", None, 4.0)
        if st == 200 and isinstance(mj, dict):
            current = str(((mj.get("engine") or {}).get("engine") or "")).strip()
    except Exception:  # noqa: BLE001
        pass
    latest = ""
    url = ""
    try:
        import urllib.request
        req = urllib.request.Request(
            _GH_LATEST,
            headers={"User-Agent": "hermes-basalt-lifecycle",
                     "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=8) as r:
            rel = json.loads(r.read().decode("utf-8", "replace"))
        latest = str(rel.get("tag_name") or "").strip()
        url = str(rel.get("html_url") or "").strip()
    except Exception as e:  # noqa: BLE001
        out["engine_error"] = str(e)[:200]
    out["engine"] = {
        "current": current, "latest": latest, "url": url,
        "installed": bool(current or _engine_executable_found()),
        "update": bool(latest and current and _version_key(latest) > _version_key(current)),
    }
    # Model in use: resident alias + configured pack vs packs on disk.
    resident = ""
    try:
        h = c.health(_BASE) or {}
        resident = str(h.get("model") or "").strip()
    except Exception:  # noqa: BLE001
        pass
    pack = ""
    try:
        cfg, _p = _read_engine_config()
        entry = _model_entry(cfg)
        if isinstance(entry, dict):
            pack = str(entry.get("model") or "").strip()
    except Exception:  # noqa: BLE001
        pass
    on_disk = []
    try:
        d, _exe = launcher().find_engine()
        if d:
            for f in sorted(Path(d, "models").glob("*.basalt")):
                try:
                    on_disk.append({"id": f.stem, "file": f.name, "bytes": f.stat().st_size})
                except OSError:
                    pass
    except Exception:  # noqa: BLE001
        pass
    pack_stem = Path(pack).stem.lower() if pack else ""
    others = [x for x in on_disk if x["id"].lower() != pack_stem]
    out["model"] = {
        "resident": resident, "pack": pack, "packs_on_disk": len(on_disk),
        "other_packs": [x["id"] for x in others], "update": bool(others),
    }
    return out


@router.get("/webui")
def webui():
    """Basalt's root URL for the sidebar webview.

    The desktop renderer runs at file://, which Basalt's
    `frame-ancestors 'self' http://127.0.0.1:*` CSP rejects, so the pane
    loads this root URL in its own <webview>. The probe also verifies
    that the port is actually Basalt before returning it.
    """
    try:
        req = urllib.request.Request(_BASE + "/", headers={"User-Agent": "hermes-basalt-lifecycle"})
        with urllib.request.urlopen(req, timeout=5) as r:
            r.read(256)
            if r.status != 200:
                return {"ok": False, "error": f"Basalt returned HTTP {r.status}"}
        h = client().health(_BASE)
        if not isinstance(h, dict) or h.get("service") != "basalt":
            return {"ok": False, "error": "port is not a Basalt server"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)[:200]}
    return {"ok": True, "root": _BASE + "/"}



def _install_worker_asset(asset_url: str):
    """Install an official Windows release asset safely; preserve config/models."""
    import shutil
    import subprocess
    import tempfile
    import urllib.request
    import zipfile

    d, exe = launcher().find_engine()
    if not d or not exe:
        raise RuntimeError("Basalt engine directory not found")

    if not asset_url:
        raise RuntimeError("Windows release asset not found")

    was_loaded = False
    model_name = ""
    c = client()
    try:
        h = c.health(_BASE) or {}
        was_loaded = bool(h.get("loaded"))
        model_name = str(h.get("model") or "").strip()
    except Exception:
        pass

    _set_busy(loading=True, phase="stopping", target="", error="")
    if c.is_up(_BASE):
        try:
            c.shutdown(_BASE)
        except Exception:
            pass
        deadline = time.time() + 30
        while time.time() < deadline:
            if not c.is_up(_BASE):
                break
            time.sleep(0.5)
        if c.is_up(_BASE):
            raise RuntimeError("Basalt did not stop for the update")

    preserve = ("models", "basalt_config.json", "data", "_basalt_launching",
                "_basalt_serve.log", "basalt_config.json.bak", "basalt_config.prev.json")
    backup = d.parent / (d.name + ".hermes-update-backup")
    staging = Path(tempfile.mkdtemp(prefix="basalt-update-", dir=str(d.parent)))
    try:
        if backup.exists():
            shutil.rmtree(backup)
        backup.mkdir()

        for name in preserve:
            src = d / name
            if src.exists():
                dst = backup / name
                if src.is_dir():
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(src, dst)

        zip_path = staging / "basalt-windows-x64.zip"
        req = urllib.request.Request(asset_url, headers={"User-Agent": "hermes-basalt-lifecycle"})
        _set_busy(loading=True, phase="downloading", target="", error="")
        with urllib.request.urlopen(req, timeout=180) as r:
            with zip_path.open("wb") as f:
                shutil.copyfileobj(r, f, 1024 * 1024)

        extracted = staging / "extracted"
        extracted.mkdir()
        with zipfile.ZipFile(zip_path) as z:
            bad = [x for x in z.namelist() if Path(x).is_absolute() or ".." in Path(x).parts]
            if bad:
                raise RuntimeError("update archive contains unsafe paths")
            z.extractall(extracted)

        # GitHub's ZIP has a single top-level folder named for the release.
        # Do not assume extracted is the release root.
        candidates = [extracted]
        candidates.extend(sorted((q for q in extracted.iterdir() if q.is_dir()), key=lambda q: q.name))
        candidate = next((q for q in candidates if (q / "bin" / "basalt.exe").is_file()), None)
        if candidate is None:
            raise RuntimeError("update archive did not contain bin/basalt.exe")

        _set_busy(loading=True, phase="installing", target="", error="")
        for child in d.iterdir():
            if child.name in preserve:
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()

        for child in candidate.iterdir():
            if child.name in preserve:
                continue
            dst = d / child.name
            if child.is_dir():
                shutil.copytree(child, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(child, dst)

        # Restore the user's config, models, profiles/data, and launch logs.
        for name in preserve:
            src = backup / name
            if src.exists():
                dst = d / name
                if src.is_dir():
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)

        # Install the release's pinned Python dependencies into the private .venv.
        uv = shutil.which("uv")
        if uv:
            _set_busy(loading=True, phase="syncing", target="", error="")
            r = subprocess.run([uv, "sync", "--locked"], cwd=str(d),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=600,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
            if r.returncode != 0:
                raise RuntimeError("uv sync failed: " + (r.stdout or "")[-300:].strip())

        doctor = subprocess.run([str(d / "bin" / "basalt.exe"), "doctor", "--config", str(d / "basalt_config.json")],
                                cwd=str(d), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=120,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
        if doctor.returncode != 0:
            raise RuntimeError("installed Basalt failed doctor: " + (doctor.stdout or "")[-500:].strip())

        _set_busy(loading=True, phase="starting", target="", error="")
        ok, _pid, msg = launcher().launch(c, model_path=None, base=_BASE, force_restart=True)
        if not ok:
            raise RuntimeError(msg or "engine restart failed")

        deadline = time.time() + 30
        while time.time() < deadline and not c.is_up(_BASE):
            time.sleep(0.5)
        if not c.is_up(_BASE):
            raise RuntimeError("updated Basalt did not answer /health")

        if was_loaded:
            alias = _alias_for(model_name)
            _set_busy(loading=True, phase="loading", target=alias, error="")
            deadline = time.time() + 300
            last_load = 0.0
            while time.time() < deadline:
                h = c.health(_BASE) or {}
                if h.get("loaded"):
                    break
                if time.time() - last_load >= 10:
                    try:
                        c.load_model(_BASE, alias)
                    except Exception:
                        pass
                    last_load = time.time()
                time.sleep(2)

        c.write_runtime(_PLUGIN_DIR, {"last_update_at": time.time()})
    except Exception as e:
        # Best-effort rollback for interrupted/failed downloads or extraction.
        try:
            if backup.exists():
                if c.is_up(_BASE):
                    try:
                        c.shutdown(_BASE)
                    except Exception:
                        pass
                for child in d.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
                for child in backup.iterdir():
                    dst = d / child.name
                    if child.is_dir():
                        shutil.copytree(child, dst)
                    else:
                        shutil.copy2(child, dst)
        except Exception:
            pass
        raise RuntimeError(str(e)[:300])
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        _set_busy(loading=False, phase="", target="", error="")


@router.post("/updates")
def check_updates(body: dict = None):
    body = body or {}
    if body.get("install"):
        if not _claim_worker():
            return {"ok": False, "error": "a load/unload/update is already running"}

        c = client()
        latest = ""
        asset_url = ""
        try:
            import urllib.request
            req = urllib.request.Request(
                _GH_LATEST,
                headers={"User-Agent": "hermes-basalt-lifecycle",
                         "Accept": "application/vnd.github+json"})
            with urllib.request.urlopen(req, timeout=8) as r:
                rel = json.loads(r.read().decode("utf-8", "replace"))
            latest = str(rel.get("tag_name") or "").strip()
            for asset in rel.get("assets") or []:
                name = str(asset.get("name") or "").lower()
                if "windows-x64" in name and name.endswith(".zip"):
                    asset_url = str(asset.get("browser_download_url") or "").strip()
                    break
        except Exception as e:
            _release_worker()
            return {"ok": False, "error": f"release lookup failed: {e}"[:300]}

        _spawn_worker(
            lambda: _install_worker_asset(asset_url),
            "basalt-update",
        )
        return {"ok": True, "accepted": True, "latest": latest}

    return _check_updates()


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
    env = str(os.environ.get("HERMES_HOME") or "").strip()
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
        return [], [], seen
    if not seen:
        return [], [], dict(current)  # baseline
    changed = [m for sid, m in current.items() if seen.get(sid) != m]
    if not served:
        return [], [], dict(current)
    targets = [m for m in changed if m and str(m).strip().lower() in served]
    # Sessions leaving a Basalt-served model for a non-Basalt one: unload
    # only when the resident model matches the old id and no other session
    # still points at a Basalt model (checked by _unload_now2).
    unloads = []
    for sid, m in current.items():
        old = seen.get(sid)
        if old and str(old).strip().lower() in served and (not m or str(m).strip().lower() not in served):
            unloads.append(old)
    return targets, unloads, dict(current)


def _warm_now2(model):
    try:
        c = client()
        # "Load on pick": when the toggle is off, picking a Basalt model must
        # not grab VRAM — the first prompt still wakes it via the gateway hook.
        try:
            if c.load_settings(_PLUGIN_DIR).get("autostart", True) is False:
                return
        except Exception:  # noqa: BLE001
            pass
        h = c.health(_BASE) or {}
        if h.get("loaded") and str(h.get("model") or "").strip().lower() in (
            str(model).strip().lower(), ""
        ):
            return
        if not _claim_worker():
            return
        _spawn_worker(lambda: _do_load(model), "basalt-picker-warm")
    except Exception:  # noqa: BLE001
        pass


def _unload_now2(old_model, current, served):
    """Unload the resident Basalt model when the session that was using it
    switched to another model — but only when no other session still points
    at a Basalt-served id, so switching a second chat away doesn't drop the
    model out from under the first."""
    try:
        c = client()
        h = c.health(_BASE) or {}
        if not h.get("loaded"):
            return
        resident = str(h.get("model") or "").strip().lower()
        old_l = str(old_model or "").strip().lower()
        if not resident or not old_l or not (resident == old_l or resident in old_l or old_l in resident):
            return
        others = [m for m in current.values() if m and str(m).strip().lower() in served]
        if others:
            return
        if not _claim_worker():
            return
        _spawn_worker(lambda: _do_unload(old_model), "basalt-switch-unload")
    except Exception:  # noqa: BLE001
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
                    targets, unloads, nxt = _picker_tick2(_picker_seen, current, served)
                    _picker_seen.clear()
                    _picker_seen.update(nxt)
                for m in targets:
                    _warm_now2(m)
                try:
                    _s = client().load_settings(_PLUGIN_DIR)
                    unload_on_switch = _s.get("unload_on_switch", True)
                except Exception:  # noqa: BLE001
                    unload_on_switch = True
                if unload_on_switch:
                    for m in unloads:
                        _unload_now2(m, current or {}, served)
                time.sleep(_PICKER_WATCH_S)
            except Exception:
                time.sleep(_PICKER_WATCH_S)

    try:
        threading.Thread(target=_loop, name="basalt-picker-watch", daemon=True).start()
    except Exception:
        with _picker_start_lock:
            _picker_started = False


_start_picker_watcher2()
