"""Basalt-RTX40 lifecycle provider plugin — Hermes gateway/agent half.

Registers a best-effort ``pre_api_request`` hook that starts the Basalt engine
when a request targets the ``basalt`` provider. All work is best-effort and
never raises at import or during a turn.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
import threading
from pathlib import Path
from typing import Any

MODULE_VERSION = "0.1.0"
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
    try:
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        mod.__file__ = str(path)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    except Exception:  # noqa: BLE001
        logger.debug("basalt-lifecycle: could not load %s", filename, exc_info=True)
        return None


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


def _ensure_running(base_url: str) -> None:
    try:
        client = _module("basalt_client.py")
        launcher = _module("basalt_launch.py")
        if client is None or launcher is None:
            return
        base = base_url.rstrip("/")
        if client.is_up(base):
            return
        ok, _pid, _msg = launcher.launch(client, model_path=None, base=base)
        if not ok:
            logger.debug("basalt-lifecycle: launch failed: %s", _msg)
    except Exception:  # noqa: BLE001
        logger.debug("basalt-lifecycle: ensure_running failed", exc_info=True)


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
            target=_ensure_running, args=(DEFAULT_BASE_URL,), daemon=True, name="basalt-start"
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
