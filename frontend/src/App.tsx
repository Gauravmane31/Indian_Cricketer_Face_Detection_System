import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { BrowserRouter, NavLink, Route, Routes } from 'react-router-dom'
import { isAxiosError } from 'axios'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  ChevronRight,
  ClipboardCheck,
  Clock3,
  Database,
  Download,
  Images,
  Info,
  LayoutDashboard,
  Menu,
  Moon,
  RotateCcw,
  ScanFace,
  ShieldAlert,
  Sun,
  Trash2,
  Upload,
  Users,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react'
import { api } from './services/api'
import { useSessionStats, type SessionStats } from './hooks/useSessionStats'
import type { BatchItem, BatchResponse, DecisionState, FaceResult, Health, ModelInfo, Prediction } from './types/api'
import { downloadBatchCsv } from './utils/batchCsv'
import { getContainedImageFit, scaleBoundingBox } from './utils/boundingBox'
import { validateImageFile } from './utils/imageValidation'

const Performance = lazy(() => import('./pages/Performance'))
const Players = lazy(() => import('./pages/Players'))
const DatasetManager = lazy(() => import('./pages/DatasetManager'))
const MetadataReview = lazy(() => import('./pages/MetadataReview'))

function resolveDecisionState(face: FaceResult): DecisionState {
  if (
    face.decision_state === 'unknown' ||
    face.decision_state === 'uncertain' ||
    face.decision_state === 'accepted' ||
    face.decision_state === 'recognized'
  ) {
    return face.decision_state
  }
  if (face.rejected) return 'unknown'
  if (face.uncertain) return 'uncertain'
  return 'accepted'
}

function decisionLabel(state: DecisionState): string {
  if (state === 'unknown') return 'Rejected'
  if (state === 'uncertain') return 'Uncertain'
  if (state === 'recognized') return 'Recognized'
  return 'Accepted'
}

function backendDisplayName(backend?: string): string {
  if (backend === 'prototype_cosine') return 'FaceNet + Prototype Cosine'
  if (backend === 'facenet_svm') return 'FaceNet + Linear SVM (v1)'
  return backend || 'Unavailable'
}

function decisionPillClass(state: DecisionState): string {
  if (state === 'unknown') return 'pill danger'
  if (state === 'uncertain') return 'pill warning'
  return 'pill success'
}

function useTheme() {
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    const saved = localStorage.getItem('theme')
    return saved === 'dark' ? 'dark' : 'light'
  })
  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark')
    localStorage.setItem('theme', theme)
  }, [theme])
  return { theme, setTheme }
}

function useBackend() {
  const [health, setHealth] = useState<Health | null>(null)
  const [model, setModel] = useState<ModelInfo | null>(null)
  const [online, setOnline] = useState(false)
  useEffect(() => {
    let active = true
    Promise.all([api.get<Health>('/api/health'), api.get<ModelInfo>('/api/model-info')])
      .then(([healthRes, modelRes]) => {
        if (!active) return
        setHealth(healthRes.data)
        setModel(modelRes.data)
        setOnline(true)
      })
      .catch(() => {
        if (active) setOnline(false)
      })
    return () => { active = false }
  }, [])
  return { health, model, online }
}

function PageHeader({ eyebrow, title, description }: { eyebrow: string; title: string; description: string }) {
  return (
    <div className="page-header">
      <div className="eyebrow">{eyebrow}</div>
      <h1>{title}</h1>
      <p>{description}</p>
    </div>
  )
}

function Card({ children, className = '' }: { children: React.ReactNode; className?: string }) {
  return <section className={`card ${className}`}>{children}</section>
}

function DisclaimerBar() {
  return (
    <div className="notice warning" role="note">
      <AlertTriangle size={18} className="shrink-0 mt-0.5" />
      <div>
        <strong>Experimental academic demonstration only</strong>
        <p>
          Image classification across five public-figure classes is not identity verification.
          Predictions may be incorrect, and scores are uncalibrated SVM estimates. Uploaded images stay in memory and are never stored.
        </p>
      </div>
    </div>
  )
}

function Shell() {
  const { theme, setTheme } = useTheme()
  const { health, model, online } = useBackend()
  const { stats, recordOutcome, resetSession } = useSessionStats()
  const [menuOpen, setMenuOpen] = useState(false)
  const nav = [
    ['/', 'Dashboard', LayoutDashboard],
    ['/identify', 'Face Identification', ScanFace],
    ['/batch', 'Batch Analysis', Images],
    ['/players', 'Player Explorer', Users],
    ['/metadata-review', 'Metadata Review', ClipboardCheck],
    ['/dataset', 'Dataset Manager', Database],
    ['/performance', 'Model Performance', BarChart3],
    ['/about', 'About & Model', Info],
  ] as const

  const modelStatusLabel = !online
    ? 'Offline'
    : health?.model_ready
      ? (health.embedder_loaded === false ? 'SVM ready (FaceNet lazy)' : 'Model ready')
      : 'Model not ready'

  return (
    <div className="min-h-screen bg-[var(--canvas)] text-[var(--text)]">
      <a href="#main-content" className="skip-link">Skip to main content</a>
      <aside className={`sidebar ${menuOpen ? 'open' : ''}`} aria-label="Primary navigation">
        <div className="flex h-16 items-center px-5">
          <div className="brand-mark" aria-hidden="true"><ScanFace size={19} /></div>
          <div className="ml-3 leading-tight">
            <div className="font-semibold tracking-tight">Cricket ID</div>
            <div className="text-[11px] text-[var(--muted)]">Vision Lab</div>
          </div>
          <button className="mobile-close" onClick={() => setMenuOpen(false)} aria-label="Close menu"><X size={18} /></button>
        </div>
        <nav className="mt-5 px-3 space-y-1">
          {nav.map(([to, label, Icon]) => (
            <NavLink key={to} to={to} end={to === '/'} onClick={() => setMenuOpen(false)} className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}>
              <Icon size={18} aria-hidden="true" /><span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="mt-auto p-4">
          <div className="status-card" aria-live="polite">
            {online ? <Wifi size={16} className="text-emerald-400 shrink-0" /> : <WifiOff size={16} className="text-rose-400 shrink-0" />}
            <div>
              <div className="text-xs font-medium">{online ? 'Backend connected' : 'Backend unavailable'}</div>
              <div className="text-[10px] text-[var(--nav-muted)]">{modelStatusLabel}</div>
            </div>
          </div>
        </div>
      </aside>
      {menuOpen && <button className="sidebar-backdrop" aria-label="Close navigation" onClick={() => setMenuOpen(false)} />}
      <main className="main-shell">
        <header className="topbar">
          <button className="mobile-menu" onClick={() => setMenuOpen(true)} aria-label="Open menu"><Menu size={20} /></button>
          <div className="hidden text-sm text-[var(--muted)] sm:block">Experimental face analysis workspace</div>
          <div className="ml-auto flex items-center gap-2">
            <span className={`status-dot ${online ? (health?.model_ready ? 'online' : 'warning') : ''}`} aria-hidden="true" />
            <span className="mr-2 text-xs">{online ? 'Live' : 'Offline'}</span>
            <button className="icon-button" onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')} aria-label="Toggle theme">
              {theme === 'light' ? <Moon size={17} /> : <Sun size={17} />}
            </button>
          </div>
        </header>
        <div className="content" id="main-content" tabIndex={-1}>
          <Suspense fallback={<div className="empty-state"><div className="loader" /><p>Loading view...</p></div>}>
            <Routes>
              <Route path="/" element={<Dashboard health={health} model={model} online={online} stats={stats} onReset={resetSession} />} />
              <Route path="/identify" element={<Identify onRecord={recordOutcome} modelReady={health?.model_ready ?? online} />} />
              <Route path="/batch" element={<Batch onRecord={recordOutcome} />} />
              <Route path="/players" element={<Players />} />
              <Route path="/metadata-review" element={<MetadataReview />} />
              <Route path="/dataset" element={<DatasetManager />} />
              <Route path="/performance" element={<Performance />} />
              <Route path="/about" element={<About model={model} />} />
            </Routes>
          </Suspense>
        </div>
        <footer className="app-footer">
          <span>Academic computer-vision demonstration · Not an identity verification tool</span>
          <span>Local in-memory processing · Zero image persistence</span>
        </footer>
      </main>
    </div>
  )
}

function Dashboard({
  health,
  model,
  online,
  stats,
  onReset,
}: {
  health: Health | null
  model: ModelInfo | null
  online: boolean
  stats: SessionStats
  onReset: () => void
}) {
  const avgLatency = stats.processed > 0 ? stats.totalLatencyMs / stats.processed : null
  const quickLinks = [
    ['/identify', 'Analyze a face', 'Upload a single image with overlays', ScanFace],
    ['/batch', 'Run batch analysis', 'Process up to 10 images safely', Images],
    ['/performance', 'View model metrics', 'Wilson CIs, confusion matrix & baseline', BarChart3],
  ] as const

  return (
    <>
      <PageHeader
        eyebrow="Overview"
        title="Face identification workspace"
        description="A local experimental system using FaceNet embeddings and a linear SVM."
      />
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        <Card>
          <div className="metric-label">System status</div>
          <div className="mt-3 flex items-center gap-2 text-xl font-semibold">
            {online ? <Activity className="text-emerald-500" size={20} /> : <WifiOff className="text-rose-500" size={20} />}
            {online ? 'Operational' : 'Unavailable'}
          </div>
        </Card>
        <Card>
          <div className="metric-label">Model readiness</div>
          <div className="mt-3 text-xl font-semibold">{health?.model_ready ? 'Ready' : 'Not ready'}</div>
          <div className="mt-1 text-xs text-[var(--muted)]">
            {health?.model_ready
              ? (health.embedder_loaded ? 'FaceNet loaded in memory' : 'SVM ready; FaceNet loads on first request')
              : (health?.model_error ?? 'Awaiting backend')}
          </div>
        </Card>
        <Card>
          <div className="metric-label">Active recognition classes</div>
          <div className="mt-3 text-xl font-semibold">
            {model?.supported_identity_count ?? model?.supported_players.length ?? '—'}
          </div>
          <div className="mt-1 text-xs text-[var(--muted)]">
            {model?.registry_player_count
              ? `${model.registry_player_count} registered · ${backendDisplayName(model.recognition_backend)}`
              : 'Five public-figure classes only'}
          </div>
        </Card>
        <Card>
          <div className="metric-label">Embedding dimension</div>
          <div className="mt-3 text-xl font-semibold">{model?.embedding_dimension ? `${model.embedding_dimension}D` : '—'}</div>
          <div className="mt-1 text-xs text-[var(--muted)]">Threshold: {model?.rejection.threshold?.toFixed(4) ?? '—'}</div>
        </Card>
      </div>

      <Card className="mt-4">
        <div className="section-heading">
          <div>
            <div className="metric-label">Current session only (in-memory)</div>
            <h2 className="mt-1">Session activity</h2>
          </div>
          {stats.processed > 0 && (
            <button className="secondary-button" onClick={onReset} aria-label="Reset session statistics">
              <RotateCcw size={14} />Reset
            </button>
          )}
        </div>
        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {[
            ['Processed', stats.processed],
            ['Accepted', stats.accepted],
            ['Uncertain', stats.uncertain],
            ['Rejected', stats.rejected],
            ['Avg latency', avgLatency !== null ? `${avgLatency.toFixed(1)} ms` : '—'],
          ].map(([label, val]) => (
            <div className="timing-chip" key={String(label)}>
              <span className="text-[var(--muted)]">{label}</span>
              <strong>{val}</strong>
            </div>
          ))}
        </div>
        <p className="mt-3 text-xs text-[var(--muted)]">
          Session counters reset when you refresh the page. No images, filenames, or historical usage logs are stored.
        </p>
        {stats.recent.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-2">
            {stats.recent.map(item => (
              <span className="pill" key={item.id}>
                {item.timestamp} · {item.source} · {item.outcome} ({item.durationMs.toFixed(0)} ms)
              </span>
            ))}
          </div>
        )}
      </Card>

      <div className="mt-4 grid gap-4 lg:grid-cols-[1.4fr_.6fr]">
        <Card>
          <div className="section-heading">
            <div>
              <div className="metric-label">Supported players</div>
              <h2 className="mt-1">Selected class identities</h2>
            </div>
          </div>
          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            {(model?.supported_players ?? []).map((name, i) => (
              <div className="player-row" key={name}>
                <span className="avatar" aria-hidden="true">{name.split(' ').map(p => p[0]).join('')}</span>
                <div>
                  <div className="font-medium text-sm">{name}</div>
                  <div className="text-xs text-[var(--muted)]">Class {i + 1}</div>
                </div>
              </div>
            ))}
            {!model && <div className="text-sm text-[var(--muted)]">Model information unavailable.</div>}
          </div>
        </Card>
        <Card>
          <div className="section-heading">
            <div>
              <div className="metric-label">Pipeline</div>
              <h2 className="mt-1">Active backend</h2>
            </div>
          </div>
          <div className="mt-4 space-y-3 text-sm">
            <div><div className="text-[var(--muted)] text-xs">Detector</div><div className="font-medium">OpenCV Haar Cascade</div></div>
            <div><div className="text-[var(--muted)] text-xs">Extractor</div><div className="font-medium">FaceNet (512-D embeddings)</div></div>
            <div><div className="text-[var(--muted)] text-xs">Backend / Version</div><div className="font-medium">{backendDisplayName(model?.recognition_backend)} {model?.model_version ? `· ${model.model_version}` : ''}</div></div>
            <div><div className="text-[var(--muted)] text-xs">Open-set policy</div><div className="font-medium">Recognized / Uncertain / Unknown</div></div>
          </div>
        </Card>
      </div>

      <div className="mt-4 grid gap-4 md:grid-cols-3">
        {quickLinks.map(([to, title, detail, Icon]) => (
          <NavLink key={to} to={to} className="quick-link">
            <div className="quick-icon" aria-hidden="true"><Icon size={18} /></div>
            <div>
              <div className="font-medium text-sm">{title}</div>
              <div className="text-xs text-[var(--muted)]">{detail}</div>
            </div>
            <ChevronRight className="ml-auto" size={16} />
          </NavLink>
        ))}
      </div>

      <DisclaimerBar />
    </>
  )
}

function Identify({
  onRecord,
  modelReady,
}: {
  onRecord: (entry: { source: 'single' | 'batch'; outcome: DecisionState | 'error'; faceCount: number; durationMs: number }) => void
  modelReady: boolean
}) {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const imageRef = useRef<HTMLImageElement | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const requestIdRef = useRef(0)
  const [imageFit, setImageFit] = useState(getContainedImageFit(1, 1, 1, 1))

  useEffect(() => () => {
    abortRef.current?.abort()
  }, [])
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])
  useEffect(() => {
    const image = imageRef.current
    const container = image?.parentElement
    if (!image || !container) return
    const updateFit = () => setImageFit(getContainedImageFit(
      image.naturalWidth,
      image.naturalHeight,
      container.clientWidth,
      container.clientHeight,
    ))
    updateFit()
    const observer = new ResizeObserver(updateFit)
    observer.observe(container)
    return () => observer.disconnect()
  }, [preview, prediction])

  const selectFile = (selected: File) => {
    abortRef.current?.abort()
    const issue = validateImageFile(selected)
    if (issue) { setError(issue); return }
    setFile(selected)
    setPreview(URL.createObjectURL(selected))
    setPrediction(null)
    setError('')
  }

  const clearSelection = () => {
    abortRef.current?.abort()
    setFile(null)
    setPreview('')
    setPrediction(null)
    setError('')
    setLoading(false)
  }

  const submit = async () => {
    if (!file || loading) return
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    const currentId = ++requestIdRef.current

    setLoading(true)
    setError('')
    setPrediction(null)
    const form = new FormData()
    form.append('file', file)
    try {
      const res = await api.post<Prediction>('/api/predict', form, { signal: controller.signal })
      if (currentId !== requestIdRef.current) return
      setPrediction(res.data)
      const primary = res.data.faces[0]
      if (primary) {
        onRecord({
          source: 'single',
          outcome: resolveDecisionState(primary),
          faceCount: res.data.detected_faces,
          durationMs: res.data.timings_ms.total_ms,
        })
      }
    } catch (err: unknown) {
      if (currentId !== requestIdRef.current) return
      if (isAxiosError(err) && err.code === 'ERR_CANCELED') return
      const detail = isAxiosError(err) ? err.response?.data?.detail : undefined
      if (typeof detail === 'string') {
        setError(detail)
      } else if (isAxiosError(err) && !err.response) {
        setError(`No response from backend at ${api.defaults.baseURL}: ${err.message}. Check that FastAPI is running on this address.`)
      } else if (isAxiosError(err)) {
        setError(`Backend request failed with status ${err.response?.status ?? 'unknown'}.`)
      } else {
        setError('The backend could not process this image.')
      }
      onRecord({ source: 'single', outcome: 'error', faceCount: 0, durationMs: 0 })
    } finally {
      if (currentId === requestIdRef.current) setLoading(false)
    }
  }

  return (
    <>
      <PageHeader
        eyebrow="Single image"
        title="Face identification"
        description="Upload one image containing one or more clearly visible faces. Scores are uncalibrated estimates, not verified identities."
      />
      <div className="grid gap-4 lg:grid-cols-[minmax(280px,.78fr)_1.22fr]">
        <Card>
          <div className="section-heading">
            <div><div className="metric-label">Image input</div><h2 className="mt-1">Upload</h2></div>
            {!modelReady && <span className="pill danger">Model offline</span>}
          </div>
          <label
            className={`dropzone ${dragging ? 'dragging' : ''}`}
            onDragOver={e => { e.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={e => {
              e.preventDefault()
              setDragging(false)
              const f = e.dataTransfer.files[0]
              if (f) selectFile(f)
            }}
          >
            <input type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" onChange={e => e.target.files?.[0] && selectFile(e.target.files[0])} />
            {preview ? (
              <img src={preview} alt="Selected preview" />
            ) : (
              <>
                <div className="upload-icon" aria-hidden="true"><Upload size={21} /></div>
                <strong>Drop an image here</strong>
                <span>or click to browse</span>
                <small>JPG, JPEG or PNG · 10 MB maximum</small>
              </>
            )}
          </label>
          {file && (
            <div className="mt-3 flex items-center gap-2 text-xs">
              <span className="truncate">{file.name}</span>
              <button className="icon-button ml-auto" onClick={clearSelection} aria-label="Remove"><Trash2 size={15} /></button>
            </div>
          )}
          {error && <div className="error-banner" role="alert">{error}</div>}
          <button className="primary-button mt-4 w-full" disabled={!file || loading} onClick={submit}>
            {loading ? 'Analyzing...' : 'Analyze image'}<ChevronRight size={16} />
          </button>
          <p className="mt-3 text-[11px] text-[var(--muted)]">
            Images are processed in local memory only and discarded immediately after inference.
          </p>
        </Card>
        <Card className="min-h-[380px]">
          <div className="section-heading">
            <div><div className="metric-label">Detection result</div><h2 className="mt-1">Visual analysis</h2></div>
            {prediction && (
              <div className="flex flex-wrap gap-1.5 items-center">
                {prediction.recognition_backend && (
                  <span className="pill">{backendDisplayName(prediction.recognition_backend)}</span>
                )}
                {prediction.model_version && (
                  <span className="pill">{prediction.model_version}</span>
                )}
                <span className="pill">{prediction.detected_faces} face{prediction.detected_faces !== 1 ? 's' : ''}</span>
              </div>
            )}
          </div>
          {!prediction && (
            <div className="empty-state" aria-live="polite">
              {loading ? <div className="loader" /> : <ScanFace size={28} />}
              <p>{loading ? 'Processing locally (first run loads FaceNet)...' : 'Results will appear here'}</p>
            </div>
          )}
          {prediction && (
            <div aria-live="polite">
              {preview && (
                <div className="result-image-wrap">
                  <img
                    ref={imageRef}
                    src={preview}
                    alt="Analyzed upload"
                    onLoad={e => {
                      const image = e.currentTarget
                      const container = image.parentElement
                      if (container) {
                        setImageFit(getContainedImageFit(
                          image.naturalWidth,
                          image.naturalHeight,
                          container.clientWidth,
                          container.clientHeight,
                        ))
                      }
                    }}
                  />
                  {prediction.faces.map((face, i) => {
                    const state = resolveDecisionState(face)
                    const boxClass = state === 'unknown' ? 'rejected' : state === 'uncertain' ? 'uncertain' : ''
                    const tag = state === 'unknown' ? 'Unknown' : state === 'uncertain' ? `Uncertain: ${face.predicted_player}` : face.predicted_player
                    return (
                      <div key={i} className={`face-box ${boxClass}`} style={scaleBoundingBox(face.box, imageFit)}>
                        <span>{tag}</span>
                      </div>
                    )
                  })}
                </div>
              )}
              <div className="mt-4 grid gap-3 md:grid-cols-2">
                {prediction.faces.map((face, i) => {
                  const state = resolveDecisionState(face)
                  const titleClass = state === 'unknown' ? 'unknown-title' : state === 'uncertain' ? 'uncertain-title' : 'accepted-title'
                  return (
                    <div className="face-result" key={i}>
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <div className="metric-label">Face {i + 1}</div>
                          <h3 className={titleClass}>{face.predicted_player}</h3>
                        </div>
                        <span className={decisionPillClass(state)}>{decisionLabel(state)}</span>
                      </div>
                      <div className="mt-3">
                        <div className="flex justify-between text-xs">
                          <span>{face.score_label || (prediction.recognition_backend === 'prototype_cosine' ? 'Cosine similarity (uncalibrated)' : 'Uncalibrated SVM score')}</span>
                          <strong>{face.decision_score.toFixed(3)}</strong>
                        </div>
                        <div className={`score-track ${state === 'unknown' ? 'rejected' : state === 'recognized' ? 'accepted' : state}`}>
                          <div style={{ width: `${Math.min(100, Math.max(0, face.decision_score * 100))}%` }} />
                        </div>
                        {face.score_margin !== undefined && (
                          <div className="mt-1 flex justify-between text-[11px] text-[var(--muted)]">
                            <span>Top-1 vs Top-2 margin</span>
                            <span>{face.score_margin.toFixed(3)}</span>
                          </div>
                        )}
                      </div>
                      <p className="mt-2 text-[11px] text-[var(--muted)]">{face.score_semantics}</p>
                      {face.uncertainty_reasons && face.uncertainty_reasons.length > 0 && (
                        <div className="quality-warning">{face.uncertainty_reasons.join(' ')}</div>
                      )}
                      {face.alternatives.length > 0 && (
                        <div className="mt-3 space-y-1">
                          <div className="text-[10px] font-semibold uppercase tracking-wide text-[var(--muted)]">Other class scores</div>
                          {face.alternatives.map(a => (
                            <div className="flex justify-between text-xs" key={a.player}>
                              <span>{a.player}</span>
                              <span>{a.score.toFixed(3)}</span>
                            </div>
                          ))}
                        </div>
                      )}
                      {face.quality.warnings.length > 0 && (
                        <div className="quality-warning">{face.quality.warnings.join(' ')}</div>
                      )}
                    </div>
                  )
                })}
              </div>
              <div className="timing-grid">
                <div className="timing-chip"><span className="text-[var(--muted)]">Decode</span><strong>{prediction.timings_ms.image_decode_ms.toFixed(1)} ms</strong></div>
                <div className="timing-chip"><span className="text-[var(--muted)]">Detect</span><strong>{prediction.timings_ms.face_detection_ms.toFixed(1)} ms</strong></div>
                <div className="timing-chip"><span className="text-[var(--muted)]">FaceNet</span><strong>{prediction.timings_ms.embedding_extraction_ms !== null ? `${prediction.timings_ms.embedding_extraction_ms.toFixed(1)} ms` : '—'}</strong></div>
                <div className="timing-chip"><span className="text-[var(--muted)]">SVM</span><strong>{prediction.timings_ms.classification_ms !== null ? `${prediction.timings_ms.classification_ms.toFixed(2)} ms` : '—'}</strong></div>
                <div className="timing-chip"><span className="text-[var(--muted)] flex items-center gap-1"><Clock3 size={11} />Total</span><strong>{prediction.timings_ms.total_ms.toFixed(1)} ms</strong></div>
              </div>
            </div>
          )}
        </Card>
      </div>
      <DisclaimerBar />
    </>
  )
}

function Batch({
  onRecord,
}: {
  onRecord: (entry: { source: 'single' | 'batch'; outcome: DecisionState | 'error'; faceCount: number; durationMs: number }) => void
}) {
  const [files, setFiles] = useState<File[]>([])
  const [items, setItems] = useState<BatchItem[]>([])
  const [invalidItems, setInvalidItems] = useState<BatchItem[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const [batchTotalMs, setBatchTotalMs] = useState<number | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => () => { abortRef.current?.abort() }, [])

  const choose = (selected: FileList | File[]) => {
    const array = Array.from(selected)
    if (array.length > 10) {
      setError('Maximum batch size is 10 images.')
      return
    }
    const validFiles: File[] = []
    const invalid: BatchItem[] = []
    array.forEach(file => {
      const issue = validateImageFile(file)
      if (issue) invalid.push({ filename: file.name, status: 'error', prediction: null, error: issue })
      else validFiles.push(file)
    })
    setFiles(validFiles)
    setInvalidItems(invalid)
    setItems(invalid)
    setBatchTotalMs(null)
    setError(invalid.length ? `${invalid.length} invalid file(s) will be skipped; valid files will continue.` : '')
  }

  const run = async () => {
    if (loading) return
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    setLoading(true)
    setError('')
    setItems(invalidItems)
    if (files.length === 0) {
      setLoading(false)
      return
    }
    const form = new FormData()
    files.forEach(file => form.append('files', file))
    try {
      const res = await api.post<BatchResponse>('/api/predict/batch', form, { signal: controller.signal })
      const combined = [...invalidItems, ...res.data.items]
      setItems(combined)
      setBatchTotalMs(res.data.batch_timings_ms?.total_ms ?? null)
      res.data.items.forEach(item => {
        const primary = item.prediction?.faces[0]
        if (item.status === 'error' || !primary || !item.prediction) {
          onRecord({ source: 'batch', outcome: 'error', faceCount: 0, durationMs: 0 })
        } else {
          onRecord({
            source: 'batch',
            outcome: resolveDecisionState(primary),
            faceCount: item.prediction.detected_faces,
            durationMs: item.prediction.timings_ms.total_ms,
          })
        }
      })
    } catch (err: unknown) {
      if (isAxiosError(err) && err.code === 'ERR_CANCELED') return
      const detail = isAxiosError(err) ? err.response?.data?.detail : undefined
      setError(typeof detail === 'string' ? detail : 'Batch processing failed.')
    } finally {
      setLoading(false)
    }
  }

  const summary = items.reduce(
    (acc, item) => {
      if (item.status === 'error' || !item.prediction) acc.errors += 1
      else {
        const face = item.prediction.faces[0]
        if (!face) acc.errors += 1
        else {
          const state = resolveDecisionState(face)
          if (state === 'accepted') acc.accepted += 1
          else if (state === 'uncertain') acc.uncertain += 1
          else acc.rejected += 1
        }
      }
      return acc
    },
    { accepted: 0, uncertain: 0, rejected: 0, errors: 0 },
  )

  return (
    <>
      <PageHeader
        eyebrow="Multiple images"
        title="Batch analysis"
        description="Process up to 10 images in a single batched FaceNet + SVM call. Invalid items fail individually without blocking valid files."
      />
      <div className="grid gap-4 lg:grid-cols-[340px_1fr]">
        <Card>
          <div className="section-heading"><div><div className="metric-label">Batch input</div><h2 className="mt-1">Select images</h2></div></div>
          <label
            className={`dropzone compact ${dragging ? 'dragging' : ''}`}
            onDragOver={e => { e.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={e => {
              e.preventDefault()
              setDragging(false)
              if (e.dataTransfer.files.length > 0) choose(e.dataTransfer.files)
            }}
          >
            <input type="file" multiple accept=".jpg,.jpeg,.png" onChange={e => e.target.files && choose(e.target.files)} />
            <Upload size={22} />
            <strong>{files.length ? `${files.length} selected` : 'Choose multiple files'}</strong>
            <small>Drag & drop or browse · Max 10 · 10 MB each</small>
          </label>
          {error && <div className="error-banner" role="alert">{error}</div>}
          <div className="mt-4 flex gap-2">
            <button className="primary-button flex-1" disabled={!files.length || loading} onClick={run}>
              {loading ? 'Processing...' : 'Run batch'}
            </button>
            <button className="icon-button" onClick={() => { abortRef.current?.abort(); setFiles([]); setItems([]); setInvalidItems([]); setBatchTotalMs(null); setError('') }} aria-label="Clear">
              <Trash2 size={16} />
            </button>
          </div>
          {items.length > 0 && (
            <button className="secondary-button mt-3 w-full" onClick={() => downloadBatchCsv(items)}>
              <Download size={15} />Export CSV
            </button>
          )}
        </Card>
        <Card>
          <div className="section-heading">
            <div><div className="metric-label">Results</div><h2 className="mt-1">Batch queue</h2></div>
            {items.length > 0 && <span className="pill">{items.length} processed</span>}
          </div>
          {items.length > 0 && (
            <div className="timing-grid">
              <div className="timing-chip"><span className="text-[var(--muted)]">Accepted</span><strong>{summary.accepted}</strong></div>
              <div className="timing-chip"><span className="text-[var(--muted)]">Uncertain</span><strong>{summary.uncertain}</strong></div>
              <div className="timing-chip"><span className="text-[var(--muted)]">Rejected</span><strong>{summary.rejected}</strong></div>
              <div className="timing-chip"><span className="text-[var(--muted)]">Errors</span><strong>{summary.errors}</strong></div>
              <div className="timing-chip"><span className="text-[var(--muted)]">Batch total</span><strong>{batchTotalMs !== null ? `${batchTotalMs.toFixed(1)} ms` : '—'}</strong></div>
            </div>
          )}
          {loading && <div className="empty-state"><div className="loader" /><p>Processing batch...</p></div>}
          {!loading && items.length === 0 && <div className="empty-state"><Images size={28} /><p>Batch results will appear here</p></div>}
          <div className="mt-4 space-y-2">
            {items.map((item, i) => {
              const faces = item.prediction?.faces ?? []
              const primary = faces[0]
              const state = primary ? resolveDecisionState(primary) : null
              const statusColor = item.status === 'error'
                ? 'unknown-title'
                : state === 'unknown'
                  ? 'unknown-title'
                  : state === 'uncertain'
                    ? 'uncertain-title'
                    : 'accepted-title'
              return (
                <div className="batch-row" key={`${item.filename}-${i}`}>
                  <div className="batch-index">{i + 1}</div>
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-medium text-sm">{item.filename}</div>
                    <div className="text-xs text-[var(--muted)]">
                      {item.error || `${item.prediction?.detected_faces ?? 0} face(s) detected`}
                      {faces.length > 1 ? ` · ${faces.map(f => f.predicted_player).join(', ')}` : ''}
                    </div>
                  </div>
                  <div className="ml-auto text-right">
                    <div className={`text-sm font-medium ${statusColor}`}>
                      {item.status === 'error' ? 'Error' : primary?.predicted_player}
                    </div>
                    <div className="text-xs text-[var(--muted)]">
                      {primary ? `score ${primary.decision_score.toFixed(3)}` : ''}
                      {item.prediction ? ` · ${item.prediction.timings_ms.total_ms.toFixed(1)} ms` : ''}
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        </Card>
      </div>
      <DisclaimerBar />
    </>
  )
}

function About({ model }: { model: ModelInfo | null }) {
  return (
    <>
      <PageHeader
        eyebrow="Documentation"
        title="About & model information"
        description="Architecture, provenance, privacy guarantees, and responsible-use boundaries."
      />
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <div className="metric-label">Intended academic use</div>
          <h2 className="mt-2 font-semibold">Indian cricket player face classification</h2>
          <p className="mt-2 text-sm leading-6 text-[var(--muted)]">
            Demonstrates an end-to-end computer vision pipeline using OpenCV Haar Cascade detection,
            pretrained 512-dimensional FaceNet embeddings, a class-balanced linear SVM, and open-set rejection
            across five selected public-figure classes.
          </p>
        </Card>
        <Card>
          <div className="metric-label">Inference pipeline</div>
          <div className="mt-3 pipeline">
            {[
              'JPEG/PNG magic-byte check & EXIF-oriented decode',
              'OpenCV Haar Cascade detection (deterministic ordering)',
              '224 × 224 RGB crop + quality heuristics',
              'Pretrained FaceNet 512-D embedding extraction',
              'Linear SVM + threshold & uncertainty margin check',
            ].map((step, i) => (
              <div key={step}><span>{i + 1}</span>{step}</div>
            ))}
          </div>
        </Card>
        <Card>
          <div className="metric-label">Supported classes & policy</div>
          <div className="mt-3 flex flex-wrap gap-2">
            {(model?.supported_players ?? []).map(name => <span className="pill" key={name}>{name}</span>)}
          </div>
          {!model && <div className="mt-3 text-sm text-[var(--muted)]">Model information unavailable.</div>}
          <div className="mt-4 space-y-1 text-sm">
            <div><strong>Rejection threshold:</strong> {model?.rejection.threshold?.toFixed(5) ?? 'Unavailable'}</div>
            <div><strong>Uncertain margin:</strong> {model?.rejection.uncertain_margin_threshold ?? '0.15'} · <strong>Score band:</strong> +{model?.rejection.uncertain_score_band ?? '0.08'}</div>
          </div>
        </Card>
        <Card>
          <div className="metric-label">Privacy guarantees</div>
          <ul className="mt-3 list-disc space-y-1.5 pl-5 text-sm text-[var(--muted)]">
            <li>Uploaded images are processed strictly in memory and never saved to disk.</li>
            <li>No image content, filenames, or personal data are written to application logs.</li>
            <li>No telemetry, external API calls, or cloud uploads occur during inference.</li>
            <li>User uploads are never used for model training or embedding caching.</li>
          </ul>
        </Card>
      </div>
      <Card className="mt-4">
        <div className="flex items-center gap-2 text-sm font-semibold">
          <ShieldAlert size={18} className="text-[var(--danger)]" />
          Prohibited consequential uses & limitations
        </div>
        <p className="mt-2 text-sm leading-6 text-[var(--muted)]">
          This system must <strong>not</strong> be used for surveillance, law enforcement, access control,
          employee screening, identity verification, tracking private individuals, or any consequential decision.
          Dataset labels from Kaggle remain <strong>Pending</strong> manual verification, and evaluation uses only
          13 held-out known images and 81 other-cricketer unknown images.
        </p>
      </Card>
    </>
  )
}

export default function App() {
  return <BrowserRouter><Shell /></BrowserRouter>
}
