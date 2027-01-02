"""Basalt-RTX40 lifecycle provider plugin — Hermes gateway/agent half.

Registers a best-effort ``pre_api_request`` hook that starts the Basalt engine
when a request targets the ``basalt`` provider. All work is best-effort and
never raises at import or during a turn.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

MODULE_VERSION = "1.0.0"
PROVIDER = "basalt"
DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_V1 = "http://127.0.0.1:8080/v1"

logger = logging.getLogger("basalt-lifecycle")

_PLUGIN_DIR = Path(__file__).resolve().parent


def _module(filename: str):
    path = _PLUGIN_DIR / filename
    if not path.is_file():
        return None
    name = "basalt_lifecycle_" + filename[:-3]
    cached = sys.modules.get(name)
    if cached is not None and getattr(cached, "__file__", "") == str(path):
        return cached
    try:
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        mod.__file__ = str(path)
        spec.loader.exec_module(mod)
    except Exception:  # noqa: BLE001
        logger.debug("basalt-lifecycle: could not load %s", filename, exc_info=True)
        return None
    # Cache only after a successful exec (see dashboard half).
    sys.modules[name] = mod
    return mod


def _provider_matches(provider, base_url, target, target_url) -> bool:
    if (provider or "").strip().lower() == (target or "").strip().lower():
        return True
    try:
        from urllib.parse import urlparse

        a = urlparse((base_url or "").strip())
        b = urlparse((target_url or "").strip())
        if not (a.hostname and b.hostname):
            return False
        ha, hb = a.hostname.lower(), b.hostname.lower()
        loop = {"localhost", "127.0.0.1", "::1"}
        same_host = ha == hb or (ha in loop and hb in loop)
        pa = a.port or (443 if (a.scheme or "").lower() == "https" else 80)
        pb = b.port or (443 if (b.scheme or "").lower() == "https" else 80)
        return same_host and pa == pb
    except Exception:  # noqa: BLE001
        return False


_LOAD_IN_FLIGHT_LOCK = threading.Lock()
_LOAD_IN_FLIGHT = False


def _resolve_alias(launcher, model: str) -> str:
    """Map a requested model id/stem to its configured Basalt alias."""
    want = str(model or "").strip().lower()
    if not want:
        return ""
    want_stem = Path(want).stem
    try:
        d, _exe = launcher.find_engine()
        cfg_path = Path(d) / "basalt_config.json" if d else None
        if not cfg_path or not cfg_path.is_file():
            return ""
        models = json.loads(cfg_path.read_text(encoding="utf-8")).get("models") or []
    except Exception:  # noqa: BLE001
        return ""
    for entry in models:
        if not isinstance(entry, dict):
            continue
        alias = str(entry.get("alias") or "").strip()
        stem = Path(str(entry.get("model") or "")).stem
        if alias and (want == alias.lower() or want == (stem.lower() if stem else "") or (want_stem and want_stem == stem.lower())):
            return alias
    return ""


def _load_model_bg(client, base: str, model: str) -> None:
    """Load `model` on a daemon thread, one load at a time. A prompt must
    never wait for a 16 GiB pack to map, and concurrent prompts must not
    stack duplicate /v1/load calls (the server would reject them, but the
    retry loop here keeps the first attempt authoritative)."""
    global _LOAD_IN_FLIGHT
    with _LOAD_IN_FLIGHT_LOCK:
        if _LOAD_IN_FLIGHT:
            return
        _LOAD_IN_FLIGHT = True

    def _run():
        global _LOAD_IN_FLIGHT
        try:
            deadline = time.time() + 300
            last_try = 0.0
            failures = 0
            while time.time() < deadline:
                # Health first: if the model became resident in the race
                # window (server auto-load / another loader), don't issue
                # a redundant /v1/load.
                try:
                    h = client.health(base, 1.0) or {}
                except Exception:  # noqa: BLE001
                    h = {}
                if h.get("loaded"):
                    # Resident — but only stop if it's the target (substring:
                    # health reports the alias, callers may pass a file stem).
                    resident = str(h.get("model") or "").strip().lower()
                    want = str(model or "").strip().lower()
                    if not want or not resident or resident == want or resident in want or want in resident:
                        break
                if time.time() - last_try >= 10:
                    try:
                        st, payload = client.load_model(base, model)
                        if st >= 400:
                            failures += 1
                            err = ""
                            if isinstance(payload, dict):
                                err = str((payload.get("error") or {}).get("message") or payload.get("error") or "")
                            if failures >= 2:
                                logger.warning("basalt-lifecycle: load %s failed: %s", model, err or st)
                                break
                        else:
                            failures = 0
                    except Exception:  # noqa: BLE001
                        pass
                    last_try = time.time()
                time.sleep(2)
        finally:
            with _LOAD_IN_FLIGHT_LOCK:
                _LOAD_IN_FLIGHT = False

    try:
        threading.Thread(target=_run, name="basalt-request-load", daemon=True).start()
    except Exception:  # noqa: BLE001
        with _LOAD_IN_FLIGHT_LOCK:
            _LOAD_IN_FLIGHT = False


def _ensure_running(base_url: str, model: str = "") -> None:
    try:
        client = _module("basalt_client.py")
        launcher = _module("basalt_launch.py")
        if client is None or launcher is None:
            return
        base = base_url.rstrip("/")
        if not client.is_up(base):
            ok, _pid, _msg = launcher.launch(client, model_path=None, base=base)
            if not ok:
                logger.debug("basalt-lifecycle: launch failed: %s", _msg)
                return
        # Server is up (just started or already running): if the model is
        # idle-unloaded, wake the requested one. Fall through after a fresh
        # launch too — a server that starts without auto-loading must not
        # leave the first prompt hanging.
        try:
            h = client.health(base, 1.0) or {}
        except Exception:  # noqa: BLE001
            h = {}
        if h and not h.get("loaded") and not h.get("loading"):
            # Resolve the REQUESTED model to its config alias first: /health
            # reports the first configured model even while unloaded, so using
            # it first would wake glimmer when the user asked for Qwen (two
            # models loading at once). Fall back to health's alias only when
            # no requested model maps to a configured entry.
            target = (_resolve_alias(launcher, model)
                      or str(model or "").strip()
                      or str(h.get("model") or "").strip() or "glimmer")
            _load_model_bg(client, base, target)
    except Exception:  # noqa: BLE001
        logger.debug("basalt-lifecycle: ensure-running failed", exc_info=True)


def on_pre_api_request(**kwargs) -> None:
    try:
        provider = str(kwargs.get("provider") or "")
        base_url = str(kwargs.get("base_url") or "")
        if not _provider_matches(provider, base_url, PROVIDER, DEFAULT_V1):
            # also match by endpoint against default base
            if not _provider_matches(provider, base_url, PROVIDER, DEFAULT_BASE_URL):
                return
        if kwargs.get("retry_count") not in (0, None):
            return
        threading.Thread(
            target=_ensure_running,
            args=(base_url or DEFAULT_BASE_URL, str(kwargs.get("model") or "")),
            daemon=True, name="basalt-start",
        ).start()
    except Exception:  # noqa: BLE001
        logger.debug("basalt-lifecycle: pre_api_request failed", exc_info=True)


def on_transform_api_error_classification(**kwargs):
    return None


def register(ctx) -> None:
    try:
        ctx.register_hook("pre_api_request", on_pre_api_request)
    except Exception:  # noqa: BLE001
        logger.debug("basalt-lifecycle: register pre_api_request failed", exc_info=True)
    try:
        ctx.register_hook("transform_api_error_classification", on_transform_api_error_classification)
    except Exception:  # noqa: BLE001
        pass
    logger.info("basalt-lifecycle registered (v%s)", MODULE_VERSION)
