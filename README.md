# Basalt lifecycle — Hermes status-bar chip + provider

Local [Basalt-RTX40](https://github.com/FahadAlAlawi/basalt-RTX40) (CUDA, Ada sm_89 / RTX 4090) residency for Hermes Agent. Adds a status-bar chip with live decode **t/s** and the loaded model, one-click **Load / Unload** of found `*.basalt` packs, a chip-adjustable **idle auto-sleep** setting, Hermes model-picker **auto-load**, and a sidebar pane embedding the Basalt web UI.

## Provider

Registered in Hermes config as an OpenAI-compatible custom provider (no hand-edited YAML):

```
hermes config set providers.basalt.base_url http://127.0.0.1:8080/v1
hermes config set providers.basalt.api_key  basalt-local
```

Basalt runs unauthenticated on loopback; the placeholder key is only to satisfy OpenAI clients. Hermes' native `/v1/models` discovery lists the single loaded GLimmer pack.

## How it works

- **Chip** (`desktop/plugin.js`): polls the dashboard API; `Load`/`Unload` per model row; selection-box rows for **Load on pick** (picker auto-load), **Unload on switch**, **Idle unload** (5m/15m/off, activity-based via `/slots`), and **engine config** — KV cache (int8/nvfp4 only), max context (64K/128K/256K/512K), and slots (1–4, config `max-running`); changing one writes `basalt_config.json` and restarts the server (reloading the model only if it was resident). The chip shows decode-only t/s; vision is left at the engine's dynamic default (no chip row). Opens the Basalt page (`http://127.0.0.1:8080/`) in a Hermes sidebar `SandboxedFrame` on chip or picker load (`ctx.navigate('/basalt')`, with `ctx.os.openExternal` fallback).
- **Dashboard API** (`dashboard/plugin_api.py`, mounted at `/api/plugins/basalt-lifecycle/*`): `GET /status`, `POST /load`, `POST /unload`, `POST /settings`, `GET|POST /config`; background workers for the slow load/unload drain and config restart (stop via `/shutdown`, relaunch, reload the model); a daemon idle watcher calls Basalt's native `/sleep` after the configured idle minutes of no generation (`/wake` or a new load resumes); a state.db picker watcher loads a session-scoped picker pick immediately (no prompt needed).
- **Agent half** (`__init__.py`): best-effort `pre_api_request` hook (provider `basalt` by slug or loopback endpoint) that starts the engine; `plugin.yaml` declares the hook.
- **Control client / launcher** (`basalt_client.py`, `basalt_launch.py`): stdlib-only HTTP to Basalt's native plane — `/health`, `/v1/models`, `/metrics`, `/slots`, `/v1/load`, `/v1/unload`, `/sleep`, `/wake`, `/pause {unload:true}`, `/shutdown` (with the `busy` drain/retry protocol). Hidden `basalt.exe serve --config` spawn (no console flash), engine auto-discovery across `Github/Basalt-RTX40`, `Basalt-4090`, `Basalt-Ada`.
- **KV / context are start-time settings** (Basalt reads its config only at server start): the chip writes `basalt_config.json` (previous file kept as `basalt_config.prev.json`) and restarts the server for them to take effect. A context too large for VRAM makes the restart fail and reports the error in the chip.
- **Settings** persist to `_settings_override.json` (git-ignored); runtime state to `_runtime.json`.

## Install

Copy/clone this folder into the Hermes plugins directory and reload Hermes:

```
C:\Users\MaJor\AppData\Local\hermes\plugins\basalt-lifecycle
```

The Basalt-RTX40 engine + an Unbound STQ-3.50 pack are expected at `C:\Users\MaJor\Github\Basalt-RTX40` (override with `BASALT_HOME`). FFmpeg shared DLLs (`avformat-63` etc.) sit next to `bin/basalt.exe` for video input; images and the web UI work without them.

## Scope / verification

- Basalt control/metrics/model endpoints and the web UI were verified against Basalt-RTX40 v0.3.20 on RTX 4090 (driver 621.47 / CUDA 13.5 / cuBLAS 13.10); image vision + FFmpeg9 video-input detection passed.
- The dashboard API + client are stdlib Python and compile cleanly. The desktop chip uses the documented `@hermes/plugin-sdk` seams (`statusBar.right`, `SIDEBAR_NAV_AREA`, `ROUTES_AREA`, `SandboxedFrame`, `ctx.rest`, `ctx.navigate`, `useQuery`, `useValue`). **A Hermes desktop reload is required to visually confirm the chip + sidebar pane**, and literal video-file chat is best click-tested via the Basalt web UI upload; the engine reports video/FFmpeg enabled.
- The gateway half registers a best-effort `pre_api_request` hook (proven Unsloth/Strata pattern); the dashboard half adds a state.db picker watcher so a picker pick loads immediately without a prompt. Wiring changes require a Hermes gateway restart + Desktop reload to take effect.

## License

MIT — see LICENSE. Basalt itself is MIT; model packs carry their own licenses (Unbound/abliterated weights derived from Meta Muse Glimmer 1.5).
