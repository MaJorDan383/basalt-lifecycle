/**
 * Basalt-RTX40 lifecycle chip — desktop half.
 *
 * Status-bar chip for the local Basalt CUDA server (OpenAI-compatible,
 * http://127.0.0.1:8080). Menu: every found *.basalt pack with a per-row
 * Load / Unload action, and selection-box controls (Load on pick, Unload on
 * switch, idle auto-sleep, engine config — KV cache precision int8/nvfp4,
 * max context, slots). The settings-only rows (Load on pick, Unload on
 * switch, idle) apply on click; the engine rows (KV, context, slots) stage
 * as a draft and are committed together by one master Apply / Reload
 * button (amber pill = staged, green = applied). Engine config writes
 * basalt_config.json and restarts the server once.
 * Vision is left at the engine's dynamic default (no chip row).
 * The status-bar button tints faint green (loaded), yellow (loading) or
 * purple (idle/unloaded).
 *
 * Picker auto-load: selecting a Basalt model in the Hermes model picker starts
 * the engine (POST /load) and opens the Basalt web UI in its own bare Hermes
 * browser window (no address bar / tabs) via openBasaltWindow(). The web UI
 * is also available as a full-page route and as a right-column pane
 * (PANES_AREA, placement 'right'). Mirrors the proven strata-lifecycle +
 * music-studio SDK seams.
 * Plain ESM, jsx() calls (no JSX syntax), namespace SDK import for back-compat.
 */
import * as sdk from '@hermes/plugin-sdk'
import { useEffect, useRef, useState } from 'react'
import { jsx } from 'react/jsx-runtime'

const {
  cn, Codicon, DropdownMenu, DropdownMenuContent, DropdownMenuItem,
  DropdownMenuSeparator, DropdownMenuTrigger,
  ROUTES_AREA, SIDEBAR_NAV_AREA, PANES_AREA, useQuery, useValue, host
} = sdk

const ID = 'basalt-lifecycle'
const PATH = '/basalt'
const BASALT_URL = 'http://127.0.0.1:8080/'
const PREVIEW_TABS_KEY = 'hermes.desktop.previewTabs.v2'
const BASALT_TAB_ID = 'url:browser-basalt'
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

// Open the Basalt web UI in its own Hermes browser window (no tabs strip,
// no address bar — just the page plus a 34px titlebar). The SDK has no
// URL-taking door, so this uses the raw preload bridge: register a pinned
// url: preview tab in the persisted store (hermes.desktop.previewTabs.v2,
// profile -> tabs) and pop it out with window.hermesDesktop.openBrowserWindow.
// The pop-out window initializes its tab store from localStorage and
// restores the tab on mount, so writing it here is enough. Returns true if
// the window was opened, false if the bridge is unavailable.
function openBasaltWindow() {
  try {
    const tab = {
      id: BASALT_TAB_ID,
      pinned: true,
      target: { kind: 'url', label: 'Basalt', source: BASALT_URL, url: BASALT_URL }
    }
    let store = {}
    try {
      const raw = window.localStorage.getItem(PREVIEW_TABS_KEY)
      const parsed = raw ? JSON.parse(raw) : null
      if (Array.isArray(parsed)) store = { default: parsed }
      else if (parsed && typeof parsed === 'object') store = parsed
    } catch { store = {} }
    const keys = Object.keys(store).length ? Object.keys(store) : ['default']
    for (const k of keys) {
      const list = Array.isArray(store[k]) ? store[k].filter((t) => t && t.id !== BASALT_TAB_ID) : []
      store[k] = [...list, tab]
    }
    if (!Object.prototype.hasOwnProperty.call(store, 'default')) store.default = [tab]
    window.localStorage.setItem(PREVIEW_TABS_KEY, JSON.stringify(store))
    const bridge = window.hermesDesktop
    console.error('[basalt-window] open', BASALT_TAB_ID, 'bridge=', !!(bridge && typeof bridge.openBrowserWindow === 'function'))
    if (bridge && typeof bridge.openBrowserWindow === 'function') {
      const r = bridge.openBrowserWindow(BASALT_TAB_ID)
      if (r && typeof r.then === 'function') r.then((v) => console.error('[basalt-window] result', JSON.stringify(v))).catch((e) => console.error('[basalt-window] error', String(e)))
      return true
    }
  } catch { /* fall through */ }
  return false
}

function label(state) {
  if (!state || state.ok === false) return 'Basalt ?'
  if (!state.server_up) return 'Basalt off'
  const m = state.loaded && state.loaded[0]
  if (m) {
    // Decode speed wins while generating; otherwise show the prefill rate.
    // Suffix marks the phase: D = decoding, P = prefilling.
    const speed = typeof state.tps === 'number' && state.tps > 0
      ? ` ${Math.round(state.tps)}t/s D`
      : typeof state.prefill_tps === 'number' && state.prefill_tps > 0
        ? ` ${Math.round(state.prefill_tps)}t/s P`
        : ''
    return `Basalt ${family(m)}${speed}`
  }
  return 'Basalt idle'
}

function BasaltFrame({ ctx }) {
  // Basalt's own web UI, fetched server-side via /webui and rendered with
  // srcDoc. A direct iframe to http://127.0.0.1:8080/ fails: the desktop
  // renderer runs at file://, which Basalt's
  // `frame-ancestors 'self' http://127.0.0.1:*` CSP rejects, so Chromium
  // parks on chrome-error://. The /webui route injects
  // <base href="http://127.0.0.1:8080/">, so the page's relative web/*.js
  // and api/* fetches still resolve against the engine. No sandbox attr:
  // srcDoc inherits the parent origin, so localStorage works (i18n.js reads
  // it unguarded at load). Loopback-only, no key.
  const [attempt, setAttempt] = useState(0)
  const [html, setHtml] = useState(null)
  const [error, setError] = useState('')
  const aliveRef = useRef(true)
  useEffect(() => {
    aliveRef.current = true
    const onMsg = (e) => {
      const d = e && e.data
      if (d && d.__basalt) console.error('[basalt-frame]', JSON.stringify(d))
    }
    window.addEventListener('message', onMsg)
    return () => { aliveRef.current = false; window.removeEventListener('message', onMsg) }
  }, [])
  useEffect(() => {
    if (typeof ctx.rest !== 'function') { setError('no ctx.rest'); return }
    let cancelled = false
    setHtml(null); setError('')
    ctx.rest('/webui', { timeoutMs: 10000 })
      .then((r) => {
        if (cancelled || !aliveRef.current) return
        if (r && r.ok && typeof r.html === 'string') setHtml(r.html)
        else setError((r && r.error) || 'Basalt web UI unavailable')
      })
      .catch((e) => { if (!cancelled && aliveRef.current) setError((e && e.message) || 'Basalt web UI unavailable') })
    return () => { cancelled = true }
  }, [ctx, attempt])
  return jsx('div', {
    style: { width: '100%', height: '100%', display: 'flex', flexDirection: 'column', minHeight: 0 },
    children: [
      html
        ? jsx('iframe', {
            key: `basalt-webui-${attempt}`,
            srcDoc: html,
            title: 'Basalt',
            style: { flex: 1, width: '100%', minHeight: 0, border: 'none', display: 'block', background: 'transparent' }
          })
        : jsx('div', {
            key: 'waiting',
            style: { flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 13, opacity: 0.7, padding: 16, textAlign: 'center' },
            children: error || 'Loading Basalt web UI…'
          }),
      jsx('div', {
        key: 'bar',
        style: { display: 'flex', alignItems: 'center', gap: 12, padding: '6px 10px', borderTop: '1px solid rgba(127,127,127,0.25)', fontSize: 12 },
        children: [
          jsx('span', { key: 'u', style: { opacity: 0.65 }, children: BASALT_URL }),
          jsx('button', {
            key: 'reload', type: 'button',
            style: { background: 'transparent', border: 'none', color: 'inherit', font: 'inherit', fontSize: 12, cursor: 'pointer', textDecoration: 'underline', padding: 0 },
            onClick: () => setAttempt((a) => a + 1),
            children: 'Reload'
          }),
          jsx('button', {
            key: 'open', type: 'button',
            style: { background: 'transparent', border: 'none', color: 'inherit', font: 'inherit', fontSize: 12, cursor: 'pointer', textDecoration: 'underline', padding: 0 },
            onClick: () => { if (!openBasaltWindow()) { try { ctx.os && ctx.os.openExternal && ctx.os.openExternal(BASALT_URL) } catch { /* noop */ } } },
            children: 'Open in Hermes window'
          })
        ]
      })
    ]
  })
}

function SelectRow({ icon, label, value, appliedValue, options, onChange, disabled, title, single, divider }) {
  // Pill-button row: plain <button>s (proven peripheral-vision pattern) —
  // always pass children inside the props object, never as a bare
  // third-array argument to jsx(), which the packaged Electron app silently
  // drops. Each pill stopPropagation + preventDefault so the menu stays open
  // while picking; onChange fires with the chosen value. `single` renders
  // icon + label + pills on ONE line (every current row) so the popup stays
  // short. `divider` draws the faint borderTop line above the row (every
  // section except the first). `value` is the draft selection, `appliedValue`
  // the committed value: draft picks render amber, applied picks green.
  const dividerStyle = divider
    ? { borderTop: '1px solid rgba(127,127,127,0.18)', marginTop: 6 }
    : {}
  const cur = String(value)
  const applied = appliedValue !== undefined ? String(appliedValue) : cur
  const pill = (o) => {
    const isDraft = String(o.value) === cur
    const isApplied = String(o.value) === applied
    const pending = isDraft && !isApplied
    return jsx('button', {
      key: String(o.value),
      type: 'button',
      'aria-pressed': isDraft,
      onClick: (e) => { e.stopPropagation(); e.preventDefault(); if (!isDraft) onChange(o.value) },
      style: {
        fontSize: 12, padding: '2px 8px', borderRadius: 6, cursor: 'pointer',
        border: pending ? '1px solid rgba(234,179,8,0.42)' : isApplied ? '1px solid rgba(34,197,94,0.42)' : '1px solid rgba(127,127,127,0.35)',
        background: pending ? 'rgba(234,179,8,0.12)' : isApplied ? 'rgba(34,197,94,0.12)' : 'rgba(127,127,127,0.07)',
        color: 'inherit', font: 'inherit',
        fontWeight: pending || isApplied ? 600 : 400
      },
      children: o.label
    })
  }
  const pillsChildren = [
    jsx('div', {
      key: 'pills',
      style: { display: 'flex', flexWrap: 'wrap', gap: 4, paddingLeft: 22 },
      children: options.map((o) => pill(o))
    })
  ]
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

// Snapshot of the committed setting values, used to seed the chip's draft.
// Draft picks are staged locally (amber pills) and only committed by the
// master Apply / Reload button.
function draftFromStatus(state) {
  const d = state || {}
  const ec = d.engine_config || {}
  return {
    // Fallbacks match the render derivations exactly, so a missing value
    // seeds the draft identical to what is displayed (no phantom pending).
    kv: String(ec.kv || ec.live_kv || '').toLowerCase(),
    ctx: String(Number(ec.max_context) || 0),
    slots: String(Number(ec.slots) || 1)
  }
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
  const [applyBusy, setApplyBusy] = useState(false)
  const [updateBusy, setUpdateBusy] = useState(false)
  const [updateNote, setUpdateNote] = useState('')
  const [draft, setDraft] = useState(null)
  const [notice, setNotice] = useState('')
  const timerRef = useRef(null)
  const aliveRef = useRef(true)
  const pickBaseline = useRef(null)
  const autoLoadRef = useRef('')
  const draftInitRef = useRef(false)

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

  // Seed the draft from the first real status; polls after that must NOT
  // reseed (an open menu keeps the user's staged picks).
  useEffect(() => {
    if (!draftInitRef.current && status.data) {
      draftInitRef.current = true
      setDraft(draftFromStatus(status.data))
    }
  }, [status.data])

  const setDraftField = (key, value) => {
    setDraft((d) => (d ? { ...d, [key]: value } : draftFromStatus(state)))
  }

  useEffect(() => {
    const d = status.data || {}
    const sb = Boolean(d.busy && d.busy.loading)
    setPollMs(sb || busyLoad ? BUSY_POLL_MS : d.server_up ? POLL_MS : DOWN_POLL_MS)
  }, [status.data, busyLoad])

  const refetchSoon = () => {
    // One chain at a time: a second action replaces the pending chain
    // instead of stacking a second set of refetches.
    if (timerRef.current) clearTimeout(timerRef.current)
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
        // Auto-open the Basalt web UI in its own Hermes browser window
        // (bare pop-out, no address bar / tabs); fall back to the sidebar
        // pane if the raw bridge is unavailable.
        if (!openBasaltWindow()) { try { if (typeof ctx.navigate === 'function') ctx.navigate(PATH) } catch { /* noop */ } }
      })
      .catch((e) => { if (aliveRef.current) { setBusyLoad(false); setNotice((e && e.message) || 'load failed'); status.refetch() } })
  }

  const setEngineConfig = (patch) => {
    if (typeof ctx.rest !== 'function') return Promise.resolve(null)
    setConfigBusy(true); setNotice('')
    return ctx.rest('/config', { method: 'POST', body: patch, timeoutMs: 30000 })
      .then((r) => {
        if (!aliveRef.current) return r
        setConfigBusy(false)
        if (r && r.ok === false) { setNotice(r.error || 'config failed'); status.refetch(); return r }
        if (r && r.saved_only) setNotice(r.message || 'Saved — applies at next restart')
        refetchSoon()
        return r
      })
      .catch((e) => { if (aliveRef.current) { setConfigBusy(false); setNotice((e && e.message) || 'config failed'); status.refetch() } return null })
  }

  // All pill picks only stage into the draft; nothing hits the engine until
  // the master Apply / Reload button commits the whole combo at once.
  const pickKv = (v) => {
    if (loadInFlight || busy || configBusy || !v || v === (draft && draft.kv)) return
    setDraftField('kv', String(v).toLowerCase())
  }
  const pickCtx = (v) => {
    const n = Number(v)
    if (loadInFlight || busy || configBusy || !Number.isFinite(n) || String(n) === (draft && draft.ctx)) return
    setDraftField('ctx', String(n))
  }
  const pickSlots = (v) => {
    const n = Number(v)
    if (loadInFlight || busy || configBusy || !Number.isFinite(n) || String(n) === (draft && draft.slots)) return
    setDraftField('slots', String(n))
  }
  // Settings-only rows (idle unload, Load on pick, Unload on switch) need no
  // engine reload, so they apply on click via /settings — no staging.
  const saveSetting = (patch) => {
    if (typeof ctx.rest !== 'function') return
    ctx.rest('/settings', { method: 'POST', body: patch, timeoutMs: 30000 })
      .then((r) => { if (aliveRef.current) { if (r && r.ok === false) setNotice(r.error || 'save failed'); status.refetch() } })
      .catch((e) => { if (aliveRef.current) { setNotice((e && e.message) || 'save failed'); status.refetch() } })
  }
  const pickIdle = (v) => {
    const n = Number(v)
    if (!Number.isFinite(n) || String(n) === idleDisplay) return
    saveSetting({ idle_minutes: n })
  }
  const pickToggle = (key) => (v) => {
    const b = v === 'true'
    const cur = key === 'autostart' ? autostart : state.unload_on_switch !== false
    if (cur === b) return
    saveSetting({ [key]: b })
  }

  // Only engine rows (KV, context, slots) stage in the draft — the settings
  // rows above apply on click. pendingCount is therefore engine-only.
  const enginePending = Boolean(draft) && (
    draft.kv !== kvNow || draft.ctx !== ctxDisplay || draft.slots !== slotsDisplay)
  const pendingCount = (draft ? [
    draft.kv !== kvNow, draft.ctx !== ctxDisplay, draft.slots !== slotsDisplay
  ].filter(Boolean).length : 0)

  const applyAll = () => {
    if (!draft || applyBusy || loadInFlight || busy || configBusy) return
    const eng = {}
    if (draft.kv !== kvNow) eng.kv = draft.kv
    if (draft.ctx !== ctxDisplay) { const n = Number(draft.ctx); if (Number.isFinite(n)) eng.max_context = n }
    if (draft.slots !== slotsDisplay) { const n = Number(draft.slots); if (Number.isFinite(n)) eng.slots = n }
    if (!Object.keys(eng).length) return
    setApplyBusy(true); setNotice('')
    Promise.allSettled([setEngineConfig(eng)]).then(() => {
      if (!aliveRef.current) return
      setApplyBusy(false)
      refetchSoon()
    })
  }
  const checkUpdates = () => {
    if (updateBusy) return
    setUpdateBusy(true); setUpdateNote('')
    ctx.rest('/updates', { method: 'POST', timeoutMs: 30000 })
      .then((r) => {
        if (!aliveRef.current) return
        setUpdateBusy(false)
        if (!r || r.ok === false) { setUpdateNote('Update check failed'); return }
        const e = r.engine || {}
        const m = r.model || {}
        const eng = e.update ? `Basalt ${e.latest} available (running ${e.current || '?'})`
          : e.latest ? `Basalt ${e.current || e.latest} — up to date`
          : 'Basalt version unknown'
        const mod = m.update ? `${m.other_packs ? m.other_packs.length : 0} other pack(s) on disk`
          : m.packs_on_disk ? `Model: ${shortModel(m.resident || m.pack || '')} — current`
          : 'Model: no packs found'
        setUpdateNote(`${eng} · ${mod}`)
      })
      .catch(() => { if (aliveRef.current) { setUpdateBusy(false); setUpdateNote('Update check failed') } })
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

  // Status-bar tint: faint green when a model is loaded, yellow while
  // loading/restarting, purple when the server is up but idle (unloaded),
  // no tint when the server is off.
  const chipTint = loadInFlight || busy || configBusy
    ? { backgroundColor: 'rgba(234,179,8,0.08)', boxShadow: 'inset 0 0 0 1px rgba(234,179,8,0.35)' }
    : resident
      ? { backgroundColor: 'rgba(34,197,94,0.07)', boxShadow: 'inset 0 0 0 1px rgba(34,197,94,0.32)' }
      : up
        ? { backgroundColor: 'rgba(168,85,247,0.07)', boxShadow: 'inset 0 0 0 1px rgba(168,85,247,0.32)' }
        : null

  return jsx(DropdownMenu, {
    // Opening the menu reseeds the draft from the committed values, so
    // staged-but-unapplied picks from a previous open are discarded.
    onOpenChange: (open) => { if (open) setDraft(draftFromStatus(state)) },
    children: [
      jsx(DropdownMenuTrigger, {
        asChild: true,
        children: jsx('button', {
          type: 'button',
          style: chipTint || undefined,
          title: resident && model ? `${model}${typeof state.tps === 'number' && state.tps > 0 ? ` · ${Math.round(state.tps)} t/s D` : typeof state.prefill_tps === 'number' && state.prefill_tps > 0 ? ` · ${Math.round(state.prefill_tps)} t/s P` : ''}` : label(state),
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
            key: 'autostart',
            icon: 'play',
            label: 'Load on pick',
            value: String(autostart),
            appliedValue: String(autostart),
            options: onOffOptions,
            onChange: pickToggle('autostart'),
            single: true,
            title: 'Load the engine when a Basalt model is picked in the Hermes model picker. Applies immediately.'
          }),
          jsx(SelectRow, {
            key: 'unload_on_switch',
            icon: 'debug-stop',
            label: 'Unload on switch',
            value: String(state.unload_on_switch !== false),
            appliedValue: String(state.unload_on_switch !== false),
            options: onOffOptions,
            onChange: pickToggle('unload_on_switch'),
            single: true,
            divider: true,
            title: 'Unload the resident model when the session that was using it switches to another model. Applies immediately.'
          }),
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'Engine (apply reloads)' }),
          jsx(SelectRow, {
            key: 'kv',
            icon: 'database',
            label: 'KV cache',
            value: draft ? draft.kv : kvDisplay,
            appliedValue: kvDisplay,
            options: kvOptions,
            onChange: pickKv,
            single: true,
            divider: true,
            disabled: loadInFlight || busy || configBusy,
            title: 'KV cache precision for the model (int8 or nvfp4). Staged — Apply & Reload writes basalt_config.json and restarts Basalt.'
          }),
          jsx(SelectRow, {
            key: 'slots',
            icon: 'layers',
            label: 'Slots',
            value: draft ? draft.slots : slotsDisplay,
            appliedValue: slotsDisplay,
            options: slotOptions,
            onChange: pickSlots,
            single: true,
            divider: true,
            disabled: loadInFlight || busy || configBusy,
            title: 'Parallel request slots (config max-running). Staged — Apply & Reload writes basalt_config.json and restarts Basalt.'
          }),
          ec.restart_required ? jsx('div', { className: NOTE, children: 'Config file differs from the running server — restart to apply.' }) : null,
          jsx(SelectRow, {
            key: 'ctx',
            icon: 'dashboard',
            label: 'Context',
            value: draft ? draft.ctx : ctxDisplay,
            appliedValue: ctxDisplay,
            options: ctxOptions,
            onChange: pickCtx,
            divider: true,
            disabled: loadInFlight || busy || configBusy,
            title: 'Max context length for the model. Staged — Apply & Reload writes basalt_config.json and restarts Basalt.'
          }),
          jsx('div', {
            key: 'apply-row',
            style: { padding: '6px 8px', borderTop: '1px solid rgba(127,127,127,0.18)', marginTop: 6 },
            onPointerDown: (e) => { e.stopPropagation() },
            children: jsx('button', {
              type: 'button',
              disabled: !pendingCount || applyBusy || loadInFlight || busy || configBusy,
              onClick: (e) => { e.stopPropagation(); e.preventDefault(); applyAll() },
              style: {
                display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6, width: '100%',
                padding: '5px 10px', borderRadius: 6, fontSize: 13, fontWeight: 600,
                cursor: pendingCount ? 'pointer' : 'default', font: 'inherit', color: 'inherit',
                border: pendingCount ? '1px solid rgba(34,197,94,0.45)' : '1px solid rgba(127,127,127,0.3)',
                background: pendingCount ? 'rgba(34,197,94,0.12)' : 'rgba(127,127,127,0.06)',
                opacity: applyBusy || loadInFlight || busy || configBusy ? 0.6 : 1
              },
              children: applyBusy ? 'Applying…'
                : enginePending ? `Apply & reload${pendingCount ? ` · ${pendingCount} pending` : ''}`
                : pendingCount ? `Apply${pendingCount ? ` · ${pendingCount} pending` : ''}`
                : 'Apply'
            })
          }),
          jsx(SelectRow, {
            key: 'idle',
            icon: 'check',
            label: 'Idle unload',
            value: idleDisplay,
            appliedValue: idleDisplay,
            options: idleOptions,
            onChange: pickIdle,
            single: true,
            divider: true,
            title: 'Idle auto-sleep: the engine releases VRAM after this many minutes without generation. Off disables it. Applies immediately.'
          }),
          jsx(DropdownMenuSeparator, {}),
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
          !notice && serverBusy.phase === 'error' && serverBusy.error ? jsx('div', { className: NOTE, children: serverBusy.error }) : null,
          jsx('div', {
            key: 'updates-row',
            style: { padding: '6px 8px', borderTop: '1px solid rgba(127,127,127,0.18)', marginTop: 6 },
            onPointerDown: (e) => { e.stopPropagation() },
            children: [
              jsx('button', {
                type: 'button',
                disabled: updateBusy,
                onClick: (e) => { e.stopPropagation(); e.preventDefault(); checkUpdates() },
                style: {
                  display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6, width: '100%',
                  padding: '5px 10px', borderRadius: 6, fontSize: 13, fontWeight: 600,
                  cursor: updateBusy ? 'default' : 'pointer', font: 'inherit', color: 'inherit',
                  border: '1px solid rgba(127,127,127,0.3)',
                  background: 'rgba(127,127,127,0.06)',
                  opacity: updateBusy ? 0.6 : 1
                },
                children: updateBusy ? 'Checking…' : 'Check for updates'
              }),
              updateNote ? jsx('div', { className: NOTE, style: { paddingTop: 4 }, children: updateNote }) : null
            ]
          })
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
.hermes-basalt-chip-label { white-space: nowrap; max-width: 30ch; overflow: hidden; text-overflow: ellipsis; }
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
    // Right-column pane: the same web UI docked in the right sidebar, in
    // addition to the full-page route and the bare browser-window pop-out.
    ctx.register({
      id: 'basalt-right',
      area: PANES_AREA,
      title: 'Basalt',
      data: {
        placement: 'right',
        dock: { pane: 'workspace', pos: 'right' },
        width: '360px',
        minWidth: '300px',
        collapsible: true,
        uncloseable: true
      },
      render: () => jsx(BasaltFrame, { ctx })
    })
  }
}
