/**
 * Basalt-RTX40 lifecycle chip — desktop half.
 *
 * Status-bar chip for the local Basalt CUDA server (OpenAI-compatible,
 * http://127.0.0.1:8080). Menu: every found *.basalt pack with a per-row
 * Load / Unload action, selection-box controls for idle auto-sleep, and
 * engine config (KV cache precision — int8/nvfp4, max context, slots)
 * that writes basalt_config.json and restarts the server. Vision is left
 * at the engine's dynamic default (no chip row).
 *
 * Picker auto-load: selecting a Basalt model in the Hermes model picker starts
 * the engine (POST /load) and opens the Basalt web UI in the Hermes sidebar
 * browser pane. Mirrors the proven strata-lifecycle + music-studio SDK seams.
 * Plain ESM, jsx() calls (no JSX syntax), namespace SDK import for back-compat.
 */
import * as sdk from '@hermes/plugin-sdk'
import { useEffect, useRef, useState } from 'react'
import { jsx } from 'react/jsx-runtime'

const {
  cn, Codicon, DropdownMenu, DropdownMenuContent, DropdownMenuItem,
  DropdownMenuSeparator, DropdownMenuTrigger, SandboxedFrame,
  ROUTES_AREA, SIDEBAR_NAV_AREA, useQuery, useValue, host
} = sdk

const ID = 'basalt-lifecycle'
const PATH = '/basalt'
const BASALT_URL = 'http://127.0.0.1:8080/'
const POLL_MS = 3000
const BUSY_POLL_MS = 1000
const DOWN_POLL_MS = 2000
const NOTE = 'px-2 pb-1 text-xs text-muted-foreground'
const MENU_LABEL =
  'px-2 py-1 text-[0.6875rem] font-semibold uppercase tracking-wide text-muted-foreground'
const IDLE_PRESETS = [5, 15, 0]

function shortModel(id) {
  if (!id) return ''
  const base = String(id).split(/[\\/]/).filter(Boolean).pop() || String(id)
  return base.replace(/\.basalt$/i, '')
}

function family(id) {
  const t = String(id || '')
  if (/glimmer/i.test(t)) return 'Glimmer'
  if (/qwen/i.test(t)) return 'Qwen'
  if (/mistral/i.test(t)) return 'Mistral'
  if (/gemma/i.test(t)) return 'Gemma'
  if (/deepseek/i.test(t)) return 'DeepSeek'
  if (/inkling/i.test(t)) return 'Inkling'
  return shortModel(t).slice(0, 8)
}

function fmtCtx(n) {
  const v = Number(n) || 0
  if (!v) return '?'
  if (v >= 1048576) return `${Math.round(v / 1048576)}M`
  if (v >= 1024) return `${Math.round(v / 1024)}K`
  return String(v)
}

function label(state) {
  if (!state || state.ok === false) return 'Basalt ?'
  if (!state.server_up) return 'Basalt off'
  const m = state.loaded && state.loaded[0]
  if (m) {
    const tps = typeof state.tps === 'number' && state.tps > 0 ? ` ${Math.round(state.tps)}t/s` : ''
    return `Basalt ${family(m)}${tps}`
  }
  return 'Basalt idle'
}

function BasaltFrame({ ctx }) {
  // First-party trusted loopback page that calls its own /v1 + /api, so the frame
  // needs same-origin (unlike an untrusted postMessage bridge). Loopback-only, no key.
  return jsx('div', {
    style: { width: '100%', height: '100%', display: 'flex', flexDirection: 'column', minHeight: 0 },
    children: [
      jsx(SandboxedFrame, {
        key: 'basalt-webui',
        src: BASALT_URL,
        title: 'Basalt',
        sandbox: 'allow-scripts allow-same-origin allow-forms allow-downloads',
        style: { flex: 1, width: '100%', border: 'none', display: 'block', background: 'transparent' }
      }),
      jsx('div', {
        key: 'bar',
        style: { display: 'flex', alignItems: 'center', gap: 12, padding: '6px 10px', borderTop: '1px solid rgba(127,127,127,0.25)', fontSize: 12 },
        children: [
          jsx('span', { key: 'u', style: { opacity: 0.65 }, children: BASALT_URL }),
          jsx('button', {
            key: 'open', type: 'button',
            style: { background: 'transparent', border: 'none', color: 'inherit', font: 'inherit', fontSize: 12, cursor: 'pointer', textDecoration: 'underline', padding: 0 },
            onClick: () => { try { ctx.os && ctx.os.openExternal && ctx.os.openExternal(BASALT_URL) } catch { /* noop */ } },
            children: 'Open in browser ↗'
          })
        ]
      })
    ]
  })
}

function SelectRow({ icon, label, value, options, onChange, disabled, title, paired, single, divider, sub }) {
  // Two-line row: header (icon + label + current value) and pill buttons, one
  // per option, active one highlighted. Plain <button>s (proven
  // peripheral-vision pattern) — always pass children inside the props
  // object, never as a bare third-array argument to jsx(), which the
  // packaged Electron app silently drops. Each pill stopPropagation +
  // preventDefault so the menu stays open while picking; onChange fires with
  // the chosen value. `paired` (Context only) lays pills in fixed rows of
  // two — first two on line one, the rest below, all sharing the same left
  // indent. `single` renders icon + label + pills on ONE line (Idle unload,
  // Slots — both fit in the menu width) so the popup stays short.
  // `divider` draws the faint borderTop line above the row (every section
  // except the first), matching the old KV subsection divider.
  // `sub` renders a compact subsection directly under the main pills
  // (KV cache under Context): smaller pills on a single indented line,
  // same green active state.
  const dividerStyle = divider
    ? { borderTop: '1px solid rgba(127,127,127,0.18)', marginTop: 6 }
    : {}
  const cur = String(value)
  const pill = (o, compact) => {
    const on = String(o.value) === cur
    return jsx('button', {
      key: String(o.value),
      type: 'button',
      'aria-pressed': on,
      onClick: (e) => { e.stopPropagation(); e.preventDefault(); if (!on) onChange(o.value) },
      style: {
        fontSize: compact ? 11 : 12, padding: compact ? '1px 6px' : '2px 8px', borderRadius: 6, cursor: 'pointer',
        border: on ? '1px solid rgba(34,197,94,0.65)' : '1px solid rgba(127,127,127,0.45)',
        background: on ? 'rgba(34,197,94,0.25)' : 'rgba(127,127,127,0.10)',
        color: 'inherit', font: 'inherit',
        fontWeight: on ? 600 : 400
      },
      children: o.label
    })
  }
  let pillsChildren
  if (paired) {
    const PILL_PAIR = 2
    const rows = []
    for (let i = 0; i < options.length; i += PILL_PAIR) {
      rows.push(jsx('div', {
        key: `pills-${i / PILL_PAIR}`,
        style: { display: 'flex', gap: 4, paddingLeft: 22, marginTop: i === 0 ? 0 : 4 },
        children: options.slice(i, i + PILL_PAIR).map((o) => pill(o, false))
      }))
    }
    pillsChildren = rows
  } else {
    pillsChildren = [
      jsx('div', {
        key: 'pills',
        style: { display: 'flex', flexWrap: 'wrap', gap: 4, paddingLeft: 22 },
        children: options.map((o) => pill(o, false))
      })
    ]
  }
  // Compact subsection (e.g. KV cache under Context): one indented line,
  // label then small pills flowing flush left — no current-value readout,
  // the active pill's green state carries it.
  if (sub && Array.isArray(sub.options) && sub.options.length) {
    const subCur = String(sub.value)
    pillsChildren.push(jsx('div', {
      key: 'sub',
      title: sub.title,
      style: {
        display: 'flex', alignItems: 'center', gap: 6,
        marginTop: 6, paddingTop: 4,
        borderTop: '1px solid rgba(127,127,127,0.18)',
        opacity: disabled ? 0.55 : 1, pointerEvents: disabled ? 'none' : 'auto'
      },
      children: [
        jsx(Codicon, { key: 'ic', name: sub.icon || 'database', className: 'shrink-0 text-xs', style: { opacity: 0.7 } }),
        jsx('span', { key: 'lb', style: { fontSize: 12, opacity: 0.7 }, children: sub.label }),
        jsx('span', {
          key: 'pills',
          style: { display: 'flex', gap: 4 },
          children: sub.options.map((o) => {
            const on = String(o.value) === subCur
            return jsx('button', {
              key: String(o.value),
              type: 'button',
              'aria-pressed': on,
              onClick: (e) => { e.stopPropagation(); e.preventDefault(); if (!on) sub.onChange(o.value) },
              style: {
                fontSize: 11, padding: '1px 6px', borderRadius: 6, cursor: 'pointer',
                border: on ? '1px solid rgba(34,197,94,0.65)' : '1px solid rgba(127,127,127,0.45)',
                background: on ? 'rgba(34,197,94,0.25)' : 'rgba(127,127,127,0.10)',
                color: 'inherit', font: 'inherit',
                fontWeight: on ? 600 : 400
              },
              children: o.label
            })
          })
        })
      ]
    }))
  }
  // Single-line mode: icon + label, then the pills flowing flush left
  // right after the label — no header row, no separate pill line, no
  // redundant current-value readout (the active pill's green state
  // carries it).
  if (single) {
    return jsx('div', {
      title,
      style: {
        display: 'flex', alignItems: 'center', gap: 8,
        padding: '4px 8px', fontSize: 13,
        opacity: disabled ? 0.55 : 1, pointerEvents: disabled ? 'none' : 'auto',
        ...dividerStyle
      },
      onPointerDown: (e) => { e.stopPropagation() },
      children: [
        jsx(Codicon, { key: 'ic', name: icon, className: 'shrink-0 text-xs' }),
        jsx('span', { key: 'lb', style: { opacity: 0.85 }, children: label }),
        jsx('span', {
          key: 'pills',
          style: { display: 'flex', gap: 4 },
          children: options.map((o) => pill(o, false))
        })
      ]
    })
  }
  return jsx('div', {
    title,
    style: {
      padding: '6px 8px', fontSize: 13,
      opacity: disabled ? 0.55 : 1, pointerEvents: disabled ? 'none' : 'auto',
      ...dividerStyle
    },
    onPointerDown: (e) => { e.stopPropagation() },
    children: [
      jsx('div', {
        key: 'hd',
        style: { display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 },
        children: [
          jsx(Codicon, { key: 'ic', name: icon, className: 'shrink-0 text-xs' }),
          jsx('span', { key: 'lb', style: { opacity: 0.85 }, children: label })
        ]
      }),
      ...pillsChildren
    ]
  })
}

function BasaltChip({ ctx }) {
  const [pollMs, setPollMs] = useState(POLL_MS)
  const status = useQuery({
    queryKey: [ID, 'status'],
    queryFn: () => ctx.rest('/status'),
    refetchInterval: pollMs
  })
  const pickedModel = useValue(host.state.model)
  const [busyUnload, setBusyUnload] = useState(false)
  const [busyLoad, setBusyLoad] = useState(false)
  const [configBusy, setConfigBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const timerRef = useRef(null)
  const aliveRef = useRef(true)
  const pickBaseline = useRef(null)
  const autoLoadRef = useRef('')

  useEffect(() => () => {
    aliveRef.current = false
    if (timerRef.current) clearTimeout(timerRef.current)
  }, [])

  const state = status.data || { ok: false }
  const up = Boolean(state.server_up)
  const loaded = state.loaded || []
  const model = loaded[0] || state.model || ''
  const resident = loaded.length > 0
  const busy = Boolean(busyUnload)
  const serverBusy = state.busy || {}
  const loadInFlight = Boolean(serverBusy.loading) || busyLoad
  const phase = serverBusy.phase || ''
  const wantModel = state.default_model || state.model || ''
  const idleMin = typeof state.idle_minutes === 'number' ? state.idle_minutes : 15
  const autostart = state.autostart !== false

  const ec = state.engine_config || {}
  // KV: only int8 / nvfp4 as selections (user's two). int8 first (docs default).
  const kvOptions = [
    { value: 'int8', label: 'int8' },
    { value: 'nvfp4', label: 'nvfp4' }
  ]
  const kvNow = String(ec.kv || ec.live_kv || '').toLowerCase()
  const kvDisplay = kvNow
  const ctxOpts = (ec.context_options && ec.context_options.length) ? ec.context_options : [65536, 131072, 262144, 524288]
  const ctxNow = Number(ec.max_context) || 0
  const ctxOptions = ctxOpts.map((n) => ({ value: String(n), label: fmtCtx(n) }))
  const ctxDisplay = String(ctxNow)
  const slotOpts = (ec.slot_options && ec.slot_options.length) ? ec.slot_options : [1, 2, 3, 4]
  const slotsNow = Number(ec.slots) || 1
  const slotOptions = slotOpts.map((n) => ({ value: String(n), label: String(n) }))
  const slotsDisplay = String(slotsNow)
  const idleOptions = IDLE_PRESETS.map((n) => ({ value: String(n), label: n > 0 ? `${n}m` : 'off' }))
  const idleDisplay = String(idleMin)

  useEffect(() => {
    setNotice('')
  }, [status.data && status.data.model, status.data && status.data.server_up])

  useEffect(() => {
    const d = status.data || {}
    const sb = Boolean(d.busy && d.busy.loading)
    setPollMs(sb || busyLoad ? BUSY_POLL_MS : d.server_up ? POLL_MS : DOWN_POLL_MS)
  }, [status.data, busyLoad])

  const refetchSoon = () => {
    let tries = 0
    const tick = () => {
      if (!aliveRef.current) return
      tries += 1
      status.refetch()
      if (tries < 10) timerRef.current = setTimeout(tick, 700)
    }
    timerRef.current = setTimeout(tick, 700)
  }

  const unload = () => {
    setBusyUnload(true); setNotice('')
    ctx.rest('/unload', { method: 'POST', body: { model }, timeoutMs: 210000 })
      .then((r) => {
        if (!aliveRef.current) return
        if (r && r.ok === false) { setBusyUnload(false); setNotice(r.error || 'unload failed'); status.refetch(); return }
        refetchSoon()
        setTimeout(() => { if (aliveRef.current) setBusyUnload(false) }, 8000)
      })
      .catch((e) => { if (aliveRef.current) { setBusyUnload(false); setNotice((e && e.message) || 'unload failed'); status.refetch() } })
  }

  const load = (modelId) => {
    const target = String(modelId || wantModel || '').trim()
    if (!target) return
    setBusyLoad(true); setNotice('')
    ctx.rest('/load', { method: 'POST', body: { model: target }, timeoutMs: 30000 })
      .then((r) => {
        if (!aliveRef.current) return
        setBusyLoad(false)
        if (r && r.ok === false) setNotice(r.error || 'load failed')
        status.refetch()
        // Auto-open the Basalt web UI in the Hermes sidebar pane on chip/picker load.
        try { if (typeof ctx.navigate === 'function') ctx.navigate(PATH) } catch { /* noop */ }
      })
      .catch((e) => { if (aliveRef.current) { setBusyLoad(false); setNotice((e && e.message) || 'load failed'); status.refetch() } })
  }

  const saveIdle = (mins) => {
    ctx.rest('/settings', { method: 'POST', body: { idle_minutes: mins } })
      .then(() => status.refetch()).catch(() => {})
  }

  const saveSetting = (key, value) => {
    ctx.rest('/settings', { method: 'POST', body: { [key]: value } })
      .then(() => status.refetch()).catch(() => {})
  }

  const pickIdle = (v) => {
    const n = Number(v)
    if (!Number.isFinite(n) || n === idleMin) return
    saveIdle(n)
  }

  const pickToggle = (key, current) => (v) => {
    const b = v === 'true'
    if (b === current) return
    saveSetting(key, b)
  }

  const setEngineConfig = (patch) => {
    if (typeof ctx.rest !== 'function') return
    setConfigBusy(true); setNotice('')
    ctx.rest('/config', { method: 'POST', body: patch, timeoutMs: 30000 })
      .then((r) => {
        if (!aliveRef.current) return
        setConfigBusy(false)
        if (r && r.ok === false) { setNotice(r.error || 'config failed'); status.refetch(); return }
        if (r && r.saved_only) setNotice(r.message || 'Saved — applies at next restart')
        refetchSoon()
      })
      .catch((e) => { if (aliveRef.current) { setConfigBusy(false); setNotice((e && e.message) || 'config failed'); status.refetch() } })
  }

  const pickKv = (v) => {
    if (loadInFlight || busy || configBusy || !v || v === kvNow) return
    setEngineConfig({ kv: v })
  }
  const pickCtx = (v) => {
    const n = Number(v)
    if (loadInFlight || busy || configBusy || !Number.isFinite(n) || n === ctxNow) return
    setEngineConfig({ max_context: n })
  }
  const pickSlots = (v) => {
    const n = Number(v)
    if (loadInFlight || busy || configBusy || !Number.isFinite(n) || n === slotsNow) return
    setEngineConfig({ slots: n })
  }
  const specOpts = (ec.spec_options && ec.spec_options.length) ? ec.spec_options : [0, 8, 16]
  const specNow = Number.isFinite(Number(ec.spec)) ? Number(ec.spec) : null
  const specOptions = specOpts.map((n) => ({ value: String(n), label: n === 0 ? 'off' : String(n) }))
  const specDisplay = specNow === null ? '' : String(specNow)
  const pickSpec = (v) => {
    const n = Number(v)
    if (loadInFlight || busy || configBusy || !Number.isFinite(n) || n === specNow) return
    setEngineConfig({ spec: n })
  }
  const onOffOptions = [
    { value: 'true', label: 'on' },
    { value: 'false', label: 'off' }
  ]

  // Hermes model-picker auto-load: a Basalt pick becomes a Load + sidebar open.
  useEffect(() => {
    const picked = String(pickedModel || '').trim()
    if (pickBaseline.current === null) { pickBaseline.current = picked; return }
    if (!picked || picked === pickBaseline.current) return
    pickBaseline.current = picked
    const d = status.data || {}
    const known = new Set([
      ...((d.models || []).map((m) => String((m && m.id) || '').toLowerCase())),
      ...(d.served_ids || []).map((x) => String(x).toLowerCase()),
      String(d.default_model || '').toLowerCase(),
      String(d.configured_model || '').toLowerCase()
    ].filter(Boolean))
    const p = picked.toLowerCase()
    const isBasalt = [...known].some((id) => id && (p === id || p.endsWith('/' + id) || p.includes(id)))
    if (!isBasalt) {
      // Switching away re-arms the auto-load: picking the same Basalt model
      // again later must load (and open the web UI) once more.
      autoLoadRef.current = ''
      return
    }
    if (d.autostart === false) return
    const resident = (d.loaded || []).map((s) => String(s).toLowerCase())
    if (resident.some((s) => s && (s === p || p.endsWith('/' + s) || s.includes(p)))) return
    if ((d.busy && d.busy.loading) || busyLoad) return
    if (autoLoadRef.current === p) return
    autoLoadRef.current = p
    load(picked)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pickedModel])

  const progressNote = loadInFlight
    ? (phase === 'loading' ? `Loading ${shortModel(serverBusy.target || wantModel)}…`
      : phase === 'unloading' ? 'Freeing VRAM…'
      : phase === 'stopping' ? 'Stopping Basalt…'
      : phase === 'starting' ? 'Starting Basalt…'
      : phase === 'restarting' ? 'Restarting Basalt…'
      : 'Starting Basalt…')
    : null

  return jsx(DropdownMenu, {
    children: [
      jsx(DropdownMenuTrigger, {
        asChild: true,
        children: jsx('button', {
          type: 'button',
          title: resident && model ? `${model}${state.tps ? ` · ${Math.round(state.tps)} t/s` : ''}` : label(state),
          className: cn('hermes-basalt-chip inline-flex h-full items-center gap-1 px-1.5 text-[0.6875rem] text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground',
            up && resident && 'hermes-basalt-chip-hot', !up && 'hermes-basalt-chip-off'),
          children: [
            jsx(Codicon, { name: busy || loadInFlight || configBusy ? 'sync' : up ? 'server-process' : 'server', spinning: Boolean(busy || loadInFlight || configBusy), className: 'hermes-basalt-chip-icon' }),
            jsx('span', { className: 'hermes-basalt-chip-label', children: label(state) })
          ]
        })
      }),
      jsx(DropdownMenuContent, {
        align: 'end',
        className: 'w-72',
        children: [
          jsx(SelectRow, {
            key: 'idle',
            icon: 'check',
            label: 'Idle unload',
            value: idleDisplay,
            options: idleOptions,
            onChange: pickIdle,
            single: true,
            title: 'Idle auto-sleep: the engine releases VRAM after this many minutes without generation. Off disables it.'
          }),
          jsx(SelectRow, {
            key: 'autostart',
            icon: 'play',
            label: 'Autostart',
            value: String(autostart),
            options: onOffOptions,
            onChange: pickToggle('autostart', autostart),
            single: true,
            divider: true,
            title: 'Load the engine when a Basalt model is picked in the Hermes model picker.'
          }),
          jsx(SelectRow, {
            key: 'unload_on_switch',
            icon: 'debug-stop',
            label: 'Unload on switch',
            value: String(state.unload_on_switch !== false),
            options: onOffOptions,
            onChange: pickToggle('unload_on_switch', state.unload_on_switch !== false),
            single: true,
            divider: true,
            title: 'Unload the resident model when the session that was using it switches to another model.'
          }),
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'Engine (apply reloads)' }),
          jsx(SelectRow, {
            key: 'slots',
            icon: 'layers',
            label: 'Slots',
            value: slotsDisplay,
            options: slotOptions,
            onChange: pickSlots,
            single: true,
            divider: true,
            disabled: loadInFlight || busy || configBusy,
            title: 'Parallel request slots (config max-running). Changing writes basalt_config.json and restarts Basalt.'
          }),
          jsx(SelectRow, {
            key: 'kv',
            icon: 'database',
            label: 'KV cache',
            value: kvDisplay,
            options: kvOptions,
            onChange: pickKv,
            single: true,
            divider: true,
            disabled: loadInFlight || busy || configBusy,
            title: 'KV cache precision for the model (int8 or nvfp4). Changing writes basalt_config.json and restarts Basalt.'
          }),
          jsx(SelectRow, {
            key: 'spec',
            icon: 'zap',
            label: 'Spec decode',
            value: specDisplay,
            options: specOptions,
            onChange: pickSpec,
            single: true,
            divider: true,
            disabled: loadInFlight || busy || configBusy,
            title: 'Speculative draft length (config spec). 0 disables speculative decode. Changing writes basalt_config.json and restarts Basalt.'
          }),
          ec.restart_required ? jsx('div', { className: NOTE, children: 'Config file differs from the running server — restart to apply.' }) : null,
          jsx(DropdownMenuSeparator, {}),
          jsx(SelectRow, {
            key: 'ctx',
            icon: 'dashboard',
            label: 'Context',
            value: ctxDisplay,
            options: ctxOptions,
            onChange: pickCtx,
            paired: true,
            divider: true,
            disabled: loadInFlight || busy || configBusy,
            title: 'Max context length for the model. Changing writes basalt_config.json and restarts Basalt.'
          }),
          jsx('div', { className: MENU_LABEL, children: 'Models' }),
          ...(state.models || []).map((entry) => {
            const rowResident = Boolean(entry.resident)
            const rowDisabled = loadInFlight || busy
            const rowBusy = rowResident ? busy : loadInFlight
            // Unsloth theme: one line — icon, then the action word (Load /
            // Unload / Loading… / Freeing VRAM…), then the muted truncated
            // model name. No pill, no second line.
            return jsx(DropdownMenuItem, {
              key: `model-${entry.id}`,
              title: entry.id,
              disabled: rowDisabled,
              onSelect: () => { if (rowDisabled) return; if (rowResident) unload(); else load(entry.id) },
              children: [
                jsx(Codicon, {
                  name: rowBusy ? 'sync' : rowResident ? 'debug-stop' : 'play',
                  spinning: Boolean(rowBusy),
                  className: 'mr-2 text-xs'
                }),
                jsx('span', {
                  className: 'font-medium',
                  children: rowResident
                    ? (busy ? 'Freeing VRAM…' : 'Unload')
                    : (loadInFlight ? 'Loading…' : 'Load')
                }),
                jsx('span', {
                  title: entry.id,
                  className: 'ml-2 truncate text-muted-foreground',
                  children: shortModel(entry.id)
                })
              ]
            })
          }),
          !(state.models || []).length ? jsx('div', { className: NOTE, children: up ? 'No models found.' : 'Basalt off — Load starts the engine.' }) : null,
          progressNote ? jsx('div', { className: NOTE, children: progressNote }) : null,
          notice ? jsx('div', { className: NOTE, children: notice }) : null,
          !notice && serverBusy.phase === 'error' && serverBusy.error ? jsx('div', { className: NOTE, children: serverBusy.error }) : null
        ]
      })
    ]
  })
}

const CHIP_CSS = `
.hermes-basalt-chip { white-space: nowrap; }
.hermes-basalt-chip-icon { font-size: 12px; opacity: .7; }
.hermes-basalt-chip-hot .hermes-basalt-chip-icon { opacity: 1; }
.hermes-basalt-chip-off .hermes-basalt-chip-label { opacity: .6; }
.hermes-basalt-chip-label { white-space: nowrap; max-width: 22ch; overflow: hidden; text-overflow: ellipsis; }
`

export default {
  id: ID,
  name: 'Basalt',
  defaultEnabled: true,
  register(ctx) {
    const style = document.createElement('style')
    style.textContent = CHIP_CSS
    document.head.append(style)
    ctx.onDispose(() => style.remove())

    ctx.register({ id: 'basalt-chip', area: 'statusBar.right', order: 34, render: () => jsx(BasaltChip, { ctx }) })
    ctx.register({ id: 'basalt-frame', area: ROUTES_AREA, data: { path: PATH }, render: () => jsx(BasaltFrame, { ctx }) })
    ctx.register({ id: 'basalt-nav', area: SIDEBAR_NAV_AREA, data: { path: PATH, label: 'Basalt', codicon: 'server-process' } })
  }
}
