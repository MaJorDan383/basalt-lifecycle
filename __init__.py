"""Basalt-RTX40 lifecycle provider plugin — Hermes gateway/agent half.

Provider `basalt` is registered in Hermes config.yaml as an OpenAI-compatible
custom provider pointing at http://127.0.0.1:8080/v1 (key stored as a Hermes
secret reference; Basalt itself runs unauthenticated on loopback). Hermes'
native /v1/models discovery lists the single loaded GLimmer pack, so no curated
model-mirror hook is required in v1.

The interactive surface is the desktop status-bar chip (desktop/plugin.js) and
the dashboard API (dashboard/plugin_api.py): live t/s + loaded model, one-click
load/unload of found *.basalt packs, chip-adjustable idle auto-sleep, Hermes
picker auto-load, and auto-opening the Basalt web UI in a sidebar pane. Engine
start is driven by the chip Load action / picker auto-load through basalt_launch.

This module is import-only and deliberately registers no gateway
pre_api_request hook: the strata plugin's desktop-app/CLI/profile autostart
contract is Strata-specific, and an unverified hook return could break a chat
turn. All entry points are best-effort; nothing here raises at import.
"""
from __future__ import annotations

MODULE_VERSION = "0.1.0"
PROVIDER = "basalt"
DEFAULT_BASE_URL = "http://127.0.0.1:8080"
