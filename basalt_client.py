"""Stdlib HTTP/control + local-state client for a Basalt-RTX40 (CUDA) server.

Shared by the Hermes gateway half (__init__.py, import-only) and the dashboard
API half (dashboard/plugin_api.py). No Hermes imports, no third-party deps.

Basalt native control plane (Basalt-RTX40 serve/api/openapi.py):
  GET  /health  /v1/models  /metrics  /slots  /props  /status
  POST /v1/load  /v1/unload  /sleep  /wake  /pause {unload:true}
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE = "http://127.0.0.1:8080"
OVERRIDE_NAME = "_settings_override.json"
RUNTIME_NAME = "_runtime.json"

DEFAULTS = {
    "autostart": True,
    "sync_models": True,
    "unload_on_switch": True,
    "idle_minutes": 15,
    "default_model": "",
}
HEALTH_TIMEOUT = 2.5
REQ_TIMEOUT = 30.0
LONG_TIMEOUT = 200.0


def api_root(base_url: str) -> str:
    return (base_url or DEFAULT_BASE).rstrip("/")


def _req(url, method="GET", payload=None, timeout=REQ_TIMEOUT):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            try:
                return r.status, json.loads(raw) if raw.strip() else {}
            except Exception:
                return r.status, {"_raw": raw[:500]}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            j = json.loads(body)
        except Exception:
            j = {"error": body[:300]}
        # Basalt external-GPU ownership protocol: full release via /pause {unload:true}.
        # If the engine reports HTTP 503 "provider overloaded / paused", wake it before retrying.
        if e.code == 503 and "/v1/" not in url:
            # Engine paused (idle-sleep / ownership release): send POST /wake
            # on the same root, then retry the original request once.
            base_url = url.rsplit("/", 1)[0] if url.count("/") > 2 else url
            try:
                _req(f"{base_url}/wake", "POST", {}, 10.0)
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    raw = r.read().decode("utf-8", "replace")
                    try:
                        return r.status, json.loads(raw) if raw else {}
                    except Exception:
                        return r.status, {"_raw": raw[:500]}
            except Exception:
                pass
            return e.code, j
        return e.code, j
    except Exception as e:  # connection refused / timeout / DNS
        return 0, {"error": str(e)}


def health(base=DEFAULT_BASE, timeout=HEALTH_TIMEOUT):
    st, j = _req(f"{api_root(base)}/health", "GET", None, timeout)
    return j if st == 200 and isinstance(j, dict) else None


def is_up(base=DEFAULT_BASE):
    return health(base, 1.2) is not None


def list_models(base=DEFAULT_BASE):
    st, j = _req(f"{api_root(base)}/v1/models", "GET", None, 5.0)
    out = []
    if st == 200 and isinstance(j, dict):
        for m in j.get("data", []) or []:
            mid = m.get("id") if isinstance(m, dict) else None
            if mid:
                out.append(str(mid))
    return out


def models_info(base=DEFAULT_BASE):
    """Full /v1/models model objects (includes kv.supported, context_length)."""
    st, j = _req(f"{api_root(base)}/v1/models", "GET", None, 5.0)
    if st == 200 and isinstance(j, dict):
        data = j.get("data")
        if isinstance(data, list):
            return [m for m in data if isinstance(m, dict)]
    return []


def shutdown(base=DEFAULT_BASE):
    """Stop the server gracefully (loopback; no API key needed). The handler
    demands an application/json body ("send an empty JSON object")."""
    return _req(f"{api_root(base)}/shutdown", "POST", {}, 20.0)


def props(base=DEFAULT_BASE):
    """Server /props payload (total_slots, n_ctx) or {}."""
    st, j = _req(f"{api_root(base)}/props", "GET", None, 5.0)
    return j if st == 200 and isinstance(j, dict) else {}


def _find_tps(obj):
    """Largest plausible DECODE t/s from /slots or /metrics.

    Decode rates only: per-slot `tok_s` and `live.tok_s` are generation
    rates. Prefill figures (`prefill_tok_s_mean` etc.) are excluded by key
    name — they run an order of magnitude faster and would otherwise win
    the max and masquerade as decode speed in the chip.
    """
    best = None

    def walk(o, in_prefill=False):
        nonlocal best
        if isinstance(o, dict):
            for k, v in o.items():
                kl = str(k).lower()
                child_prefill = in_prefill or "prefill" in kl or "prompt" in kl
                if isinstance(v, (int, float)) and v > 0 and not child_prefill and any(
                    s in kl for s in ("predicted_per_second", "tokens_per_second", "tps", "decode_tps",
                                      "gen_tps", "tok_s", "decode_tok_s")
                ):
                    if best is None or v > best:
                        best = float(v)
                walk(v, child_prefill)
        elif isinstance(o, list):
            for x in o:
                walk(x, in_prefill)

    walk(obj)
    return best


def _find_prefill_tps(obj):
    """Largest plausible PREFILL (prompt-processing) t/s from /slots or /metrics.

    Mirror of _find_tps, but only rates inside a prefill/prompt subtree (or
    whose key names prefill/prompt, e.g. `prefill_tok_s_mean`) count — those
    run an order of magnitude faster than decode and are shown with a P.
    """
    best = None

    def walk(o, in_prefill=False):
        nonlocal best
        if isinstance(o, dict):
            for k, v in o.items():
                kl = str(k).lower()
                child_prefill = in_prefill or "prefill" in kl or "prompt" in kl
                if isinstance(v, (int, float)) and v > 0 and child_prefill and any(
                    s in kl for s in ("tok_s", "tps", "per_second", "rate")
                ):
                    if best is None or v > best:
                        best = float(v)
                walk(v, child_prefill)
        elif isinstance(o, list):
            for x in o:
                walk(x, in_prefill)

    walk(obj)
    return best


def slots(base=DEFAULT_BASE):
    """GET /slots payload (list of slot dicts) or []."""
    st, j = _req(f"{api_root(base)}/slots", "GET", None, 3.0)
    return j if st == 200 and isinstance(j, list) else []


def metrics(base=DEFAULT_BASE):
    """Best-effort {tps, prefill_tps, phase, model, loaded}; never raises.

    Live only: /slots `state` is authoritative ('prefill' / 'decoding' /
    'idle') and /metrics `live` carries the instantaneous rates. The
    finders are scoped to `live` — walking the whole /metrics payload would
    pick up `requests[]` history (the last completed request's
    decode_tok_s / prompt figures) and pin the phase to decode forever.
    """
    root = api_root(base)
    h = health(base, 1.2) or {}
    tps = None
    prefill_tps = None
    states = []
    sl = slots(base)
    if sl:
        for s in sl:
            if isinstance(s, dict):
                states.append(str(s.get("state") or "").lower())
                try:
                    v = float(s.get("tok_s") or 0)
                except (TypeError, ValueError):
                    v = 0.0
                if s.get("state") == "decoding" and v > 0 and (tps is None or v > tps):
                    tps = v
    if "prefill" in states or not sl:
        st, j = _req(f"{root}/metrics", "GET", None, 4.0)
        if st == 200 and isinstance(j, dict):
            live = j.get("live") if isinstance(j.get("live"), dict) else {}
            if "prefill" in states or str(live.get("state") or "").lower() == "reading":
                prefill_tps = _find_prefill_tps(live)
            if tps is None and "decoding" in states:
                tps = _find_tps(live)
            if "prefill" not in states and "decoding" not in states and not sl:
                # No slot info at all: trust live.state as the phase signal.
                if str(live.get("state") or "").lower() == "reading":
                    prefill_tps = _find_prefill_tps(live)
                elif str(live.get("state") or "").lower() == "generating":
                    tps = _find_tps(live)
    if "prefill" in states:
        phase = "prefill"
    elif "decoding" in states or tps:
        phase = "decode"
    elif not sl and prefill_tps:
        phase = "prefill"
    else:
        phase = None
    return {"tps": tps, "prefill_tps": prefill_tps, "phase": phase,
            "model": h.get("model"), "loaded": h.get("loaded"), "health": h}


def load_model(base, model):
    return _req(f"{api_root(base)}/v1/load", "POST", {"model": model or ""}, 30.0)


def unload_model(base, model=None):
    root = api_root(base)
    st, j = _req(f"{root}/v1/unload", "POST", {"model": model or ""}, LONG_TIMEOUT)
    if st == 200:
        return st, j
    # Basalt external-GPU ownership protocol: full release via /pause {unload:true}.
    return _req(f"{root}/pause", "POST", {"unload": True}, LONG_TIMEOUT)


def sleep_model(base, model=""):
    """Idle-sleep one model: {\"model\": NAME} frees its VRAM and the next
    request wakes it. An empty body is sleep_control — every loaded model
    held until POST /wake — which nothing here sends, so always pass the
    model when one is known."""
    payload = {"model": model} if model else {}
    return _req(f"{api_root(base)}/sleep", "POST", payload, 60.0)


def wake(base):
    return _req(f"{api_root(base)}/wake", "POST", {}, 60.0)


def scan_models(models_dir):
    out = []
    p = Path(models_dir)
    if not p.is_dir():
        return out
    for f in sorted(p.glob("*.basalt")):
        try:
            sz = f.stat().st_size
        except OSError:
            sz = 0
        out.append({
            "id": f.stem,
            "file": f.name,
            "path": str(f),
            "bytes": sz,
            "gb": round(sz / 1e9, 2),
            "resident": False,
        })
    return out


def _read_json(path, default):
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
        return d if isinstance(d, dict) else dict(default)
    except Exception:
        return dict(default)


def _write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_settings(plugin_dir):
    d = Path(plugin_dir)
    over = _read_json(d / OVERRIDE_NAME, {})
    s = dict(DEFAULTS)
    for k, v in over.items():
        if k in DEFAULTS:
            s[k] = v
    return s


def save_settings(plugin_dir, patch):
    d = Path(plugin_dir)
    cur = _read_json(d / OVERRIDE_NAME, {})
    if isinstance(patch, dict):
        cur.update(patch)
    _write_json_atomic(d / OVERRIDE_NAME, cur)
    return load_settings(plugin_dir)


def read_runtime(plugin_dir):
    return _read_json(Path(plugin_dir) / RUNTIME_NAME, {})


def write_runtime(plugin_dir, data):
    d = Path(plugin_dir)
    cur = _read_json(d / RUNTIME_NAME, {})
    if isinstance(data, dict):
        cur.update(data)
    _write_json_atomic(d / RUNTIME_NAME, cur)
    return cur
