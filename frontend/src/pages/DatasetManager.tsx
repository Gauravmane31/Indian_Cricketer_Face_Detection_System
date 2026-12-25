import { useEffect, useState } from 'react'
import { isAxiosError } from 'axios'
import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  CopyCheck,
  HelpCircle,
  Images,
  ShieldCheck,
  X,
  XCircle,
} from 'lucide-react'
import { api } from '../services/api'

type DatasetSummary = {
  total_folders_scanned: number
  total_images_scanned: number
  overall_integrity_counts: Record<string, number>
  exact_duplicate_groups: number
  exact_duplicate_extra_files: number
  cross_identity_duplicate_groups: number
  by_gender: Record<string, { total_images: number; unique_valid_images: number }>
  stratified_face_detection_sample?: Record<string, {
    sampled: number
    single_face_rate: number
    outcome_counts: Record<string, number>
    mean_laplacian_blur: number | null
  }>
  license_notice: string
}

type ReviewItem = {
  item_id: string
  player_id: string
  display_name: string
  gender_category: string
  integrity_status: string
  width: number
  height: number
  extension: string
  source_dataset?: string
  license_status?: string
  duplicate_group_id?: string | null
  review_status: string
  reviewer: string
  reviewed_at_utc: string
}

type ReviewQueueResponse = {
  total: number
  decisions_recorded: number
  progress_counts?: { Pending: number; Approved: number; Rejected: number; Uncertain: number }
  items: ReviewItem[]
}

type DuplicateImage = {
  item_id: string
  player_id: string
  display_name: string
  gender_category: string
  source_folder: string
  width: number
  height: number
  integrity_status: string
  source_dataset: string
  license_status: string
  attribution_note: string
}

type DuplicateGroup = {
  group_id: string
  sha256_prefix: string
  cross_identity: boolean
  cross_gender: boolean
  player_ids: string[]
  genders: string[]
  file_count: number
  resolution_status: string
  resolved: boolean
  blocks_training: boolean
  images: DuplicateImage[]
}

type DuplicateResponse = {
  summary: {
    total_groups: number
    cross_identity_groups: number
    cross_gender_groups: number
    intra_identity_groups: number
    resolved_groups: number
    unresolved_groups: number
    unresolved_cross_identity_groups: number
    blocked_player_ids: string[]
  }
  total: number
  groups: DuplicateGroup[]
}

type ReadinessResponse = {
  min_approved_images: number
  overall: {
    total_players: number
    total_images: number
    approved_images: number
    pending_images: number
    rejected_images: number
    uncertain_images: number
    readiness_counts: Record<string, number>
  }
  by_gender: Record<string, {
    registered_players: number
    players_with_images: number
    approved_images: number
    pending_images: number
    rejected_images: number
    ready_for_training: number
    duplicate_conflicts: number
    insufficient_approved_images: number
    pending_human_review: number
    missing_authorized_images: number
  }>
}

type CohortPlayer = {
  player_id: string
  display_name: string
  gender_category: string
  career_status: string
  total_images: number
  valid_unique_images: number
  approved_images: number
  pending_images: number
  rejected_images: number
  uncertain_images: number
  duplicate_conflict: boolean
  integrity_issues: string[]
  readiness_status: string
  eligible_for_training: boolean
}

type CohortResponse = {
  min_approved_images: number
  cohort_note: string
  overall: { selected_players: number; ready_for_training: number; duplicate_conflicts: number; total_images: number; approved_images: number; pending_images: number }
  by_gender: Record<string, { selected_players: number; ready_for_training: number; duplicate_conflicts: number; total_images: number; valid_unique_images: number; approved_images: number; pending_images: number }>
  men_cohort: CohortPlayer[]
  women_cohort: CohortPlayer[]
  affected_selected_cohort_duplicates: { group_id: string; priority_label: string; player_names: string[] }[]
}

function imageUrl(itemId: string, thumb = true): string {
  const base = api.defaults.baseURL || ''
  return `${base}/api/dataset/image?item_id=${encodeURIComponent(itemId)}&thumb=${thumb ? '1' : '0'}`
}

function formatStatus(val: string): string {
  return val.replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase())
}

export default function DatasetManager() {
  const [tab, setTab] = useState<'review' | 'duplicates' | 'readiness'>('review')
  const [summary, setSummary] = useState<DatasetSummary | null>(null)
  const [queue, setQueue] = useState<ReviewQueueResponse | null>(null)
  const [dups, setDups] = useState<DuplicateResponse | null>(null)
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null)
  const [cohort, setCohort] = useState<CohortResponse | null>(null)
  const [cohortOnly, setCohortOnly] = useState(true)
  const [selectedPlayerId, setSelectedPlayerId] = useState('all')
  const [gender, setGender] = useState('all')
  const [integrity, setIntegrity] = useState('all')
  const [statusFilter, setStatusFilter] = useState('all')
  const [playerQuery, setPlayerQuery] = useState('')
  const [crossOnly, setCrossOnly] = useState(true)
  const [reviewer, setReviewer] = useState('manual-reviewer')
  const [minApproved, setMinApproved] = useState(10)
  const [previewIdx, setPreviewIdx] = useState<number | null>(null)
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [refreshTick, setRefreshTick] = useState(0)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  useEffect(() => {
    let active = true
    api.get<DatasetSummary>('/api/dataset/summary')
      .then(res => { if (active) setSummary(res.data) })
      .catch(() => { if (active) setError('Could not load large-scale dataset summary.') })
    return () => { active = false }
  }, [refreshTick])

  useEffect(() => {
    let active = true
    api.get<ReviewQueueResponse>('/api/dataset/review-queue', {
      params: {
        gender,
        integrity,
        status: statusFilter,
        player_id: selectedPlayerId,
        cohort_only: cohortOnly,
        q: playerQuery,
        limit: 24,
        offset: 0,
      },
    })
      .then(res => { if (active) setQueue(res.data) })
      .catch(() => { if (active) setError('Could not load dataset review queue.') })
    return () => { active = false }
  }, [gender, integrity, statusFilter, selectedPlayerId, cohortOnly, playerQuery, refreshTick])

  useEffect(() => {
    let active = true
    api.get<CohortResponse>('/api/dataset/cohort', {
      params: { min_approved: minApproved },
    })
      .then(res => { if (active) setCohort(res.data) })
      .catch(() => {})
    return () => { active = false }
  }, [minApproved, refreshTick])

  useEffect(() => {
    let active = true
    api.get<DuplicateResponse>('/api/dataset/duplicates', {
      params: { cross_identity_only: crossOnly },
    })
      .then(res => { if (active) setDups(res.data) })
      .catch(() => { if (active) setError('Could not load duplicate groups.') })
    return () => { active = false }
  }, [crossOnly, refreshTick])

  useEffect(() => {
    let active = true
    api.get<ReadinessResponse>('/api/dataset/readiness', {
      params: { min_approved: minApproved },
    })
      .then(res => { if (active) setReadiness(res.data) })
      .catch(() => { if (active) setError('Could not load training readiness report.') })
    return () => { active = false }
  }, [minApproved, refreshTick])

  const submitDecision = async (item: ReviewItem, decision: 'Approved' | 'Rejected' | 'Uncertain') => {
    setNotice('')
    setError('')
    try {
      await api.post('/api/dataset/review', {
        item_id: item.item_id,
        player_id: item.player_id,
        decision,
        reviewer: reviewer.trim() || 'manual-reviewer',
      })
      setNotice(`Recorded ${decision} for ${item.display_name} (${item.item_id}). Source image untouched.`)
      setRefreshTick(t => t + 1)
    } catch {
      setError('Could not record review decision.')
    }
  }

  const submitBatch = async (decision: 'Approved' | 'Rejected' | 'Uncertain') => {
    const items = (queue?.items ?? []).filter(i => selectedIds.includes(i.item_id))
    if (items.length === 0) return
    const distinctPlayers = new Set(items.map(i => i.player_id))
    if (distinctPlayers.size !== 1) {
      setError('Batch review is only permitted when all selected images belong to the exact same player.')
      return
    }
    if (!window.confirm(`Record '${decision}' for ${items.length} selected image(s) of ${items[0].display_name}?`)) {
      return
    }
    setNotice('')
    setError('')
    try {
      await api.post('/api/dataset/review/batch', {
        items: items.map(i => ({ item_id: i.item_id, player_id: i.player_id })),
        decision,
        reviewer: reviewer.trim() || 'manual-reviewer',
      })
      setNotice(`Recorded batch ${decision} for ${items.length} image(s) of ${items[0].display_name}.`)
      setSelectedIds([])
      setRefreshTick(t => t + 1)
    } catch (err: unknown) {
      const detail = isAxiosError(err) ? err.response?.data?.detail : undefined
      setError(typeof detail === 'string' ? detail : 'Batch review failed.')
    }
  }

  const resolveDup = async (
    group: DuplicateGroup,
    decision: 'same_photo' | 'different_photos' | 'exclude' | 'unresolved',
  ) => {
    setNotice('')
    setError('')
    try {
      await api.post('/api/dataset/duplicates/resolve', {
        group_id: group.group_id,
        decision,
        reviewer: reviewer.trim() || 'manual-reviewer',
      })
      setNotice(`Recorded '${decision}' for duplicate group ${group.group_id}.`)
      setRefreshTick(t => t + 1)
    } catch (err: unknown) {
      const detail = isAxiosError(err) ? err.response?.data?.detail : undefined
      setError(typeof detail === 'string' ? detail : 'Could not resolve duplicate group.')
    }
  }

  const items = queue?.items ?? []
  const activePreview = previewIdx !== null ? items[previewIdx] : null
  const progress = queue?.progress_counts
  const reviewedTotal = progress ? progress.Approved + progress.Rejected + progress.Uncertain : 0
  const allTotal = cohortOnly
    ? (cohort?.overall?.total_images ?? 535)
    : (summary?.total_images_scanned ?? 7687)
  const cohortOptions = cohort ? [...(cohort.men_cohort ?? []), ...(cohort.women_cohort ?? [])] : []

  useEffect(() => {
    if (previewIdx === null) return
    const current = items[previewIdx]
    if (!current) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPreviewIdx(null)
      else if (e.key === 'ArrowRight' || e.key.toLowerCase() === 'j') {
        setPreviewIdx(i => (i === null ? null : Math.min(items.length - 1, i + 1)))
      } else if (e.key === 'ArrowLeft' || e.key.toLowerCase() === 'k') {
        setPreviewIdx(i => (i === null ? null : Math.max(0, i - 1)))
      } else if (e.key.toLowerCase() === 'a') {
        void submitDecision(current, 'Approved')
      } else if (e.key.toLowerCase() === 'r') {
        void submitDecision(current, 'Rejected')
      } else if (e.key.toLowerCase() === 'u') {
        void submitDecision(current, 'Uncertain')
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const toggleSelect = (id: string) => {
    setSelectedIds(prev => (prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]))
  }

  const selectedPlayers = new Set(
    items.filter(i => selectedIds.includes(i.item_id)).map(i => i.player_id),
  )

  return (
    <>
      <div className="page-header flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="eyebrow">Governance, Duplicates &amp; Review</div>
          <h1>Dataset Manager</h1>
          <p>Review local source images, resolve the 19 cross-identity duplicate collisions, and track training readiness without modifying raw files.</p>
        </div>
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={reviewer}
            onChange={e => setReviewer(e.target.value)}
            placeholder="Reviewer name"
            className="h-9 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 text-xs"
            aria-label="Reviewer identifier"
          />
        </div>
      </div>

      {error && <div className="error-banner" role="alert">{error}</div>}
      {notice && <div className="notice" role="status">{notice}</div>}

      {summary && (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
          <section className="card">
            <div className="metric-label">Folders scanned</div>
            <div className="mt-2 text-2xl font-semibold">{summary.total_folders_scanned}</div>
            <div className="mt-1 text-xs text-[var(--muted)]">{summary.total_images_scanned.toLocaleString()} total files</div>
          </section>
          <section className="card">
            <div className="metric-label">Review progress</div>
            <div className="mt-2 text-2xl font-semibold">{reviewedTotal} / {allTotal}</div>
            <div className="score-track"><div style={{ width: `${Math.min(100, (reviewedTotal / Math.max(1, allTotal)) * 100)}%` }} /></div>
          </section>
          <section className="card">
            <div className="metric-label">Cross-ID dupes</div>
            <div className="mt-2 text-2xl font-semibold">{dups?.summary.unresolved_cross_identity_groups ?? summary.cross_identity_duplicate_groups}</div>
            <div className="mt-1 text-xs text-[var(--muted)]">{dups?.summary.blocked_player_ids.length ?? 30} players blocked</div>
          </section>
          <section className="card">
            <div className="metric-label">Corrupt / &gt;25 MP</div>
            <div className="mt-2 text-2xl font-semibold">{summary.overall_integrity_counts.corrupt ?? 0}</div>
            <div className="mt-1 text-xs text-[var(--muted)]">.gif unsupported: {summary.overall_integrity_counts.unsupported_format ?? 0}</div>
          </section>
          <section className="card">
            <div className="metric-label">Training ready</div>
            <div className="mt-2 text-2xl font-semibold">
              {(readiness?.by_gender.men?.ready_for_training ?? 0) + (readiness?.by_gender.women?.ready_for_training ?? 0)}
            </div>
            <div className="mt-1 text-xs text-[var(--muted)]">
              Men: {readiness?.by_gender.men?.ready_for_training ?? 0} · Women: {readiness?.by_gender.women?.ready_for_training ?? 0}
            </div>
          </section>
        </div>
      )}

      <div className="mt-4 flex flex-wrap gap-2">
        <button className={tab === 'review' ? 'primary-button' : 'secondary-button'} onClick={() => setTab('review')}>
          <Images size={15} />Image Review ({progress?.Pending ?? 0} pending)
        </button>
        <button className={tab === 'duplicates' ? 'primary-button' : 'secondary-button'} onClick={() => setTab('duplicates')}>
          <CopyCheck size={15} />Duplicate Groups ({dups?.summary.unresolved_cross_identity_groups ?? 19} cross-ID)
        </button>
        <button className={tab === 'readiness' ? 'primary-button' : 'secondary-button'} onClick={() => setTab('readiness')}>
          <ShieldCheck size={15} />Training Readiness
        </button>
      </div>

      {tab === 'review' && (
        <section className="card mt-4">
          <div className="flex flex-wrap gap-2 items-center justify-between">
            <div className="flex flex-wrap gap-2 items-center">
              <label className="flex items-center gap-1.5 text-xs font-medium">
                <input
                  type="checkbox"
                  checked={cohortOnly}
                  onChange={e => { setCohortOnly(e.target.checked); setSelectedPlayerId('all') }}
                />
                First Cohort ({cohort?.overall?.selected_players ?? 23})
              </label>
              <select
                value={selectedPlayerId}
                onChange={e => setSelectedPlayerId(e.target.value)}
                className="h-9 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-xs"
                aria-label="Filter by player"
              >
                <option value="all">All players</option>
                {cohortOptions.map(cp => (
                  <option key={cp.player_id} value={cp.player_id}>
                    {cp.display_name} ({cp.gender_category === 'women' ? 'W' : 'M'} · {cp.approved_images}/{cp.total_images} ok)
                  </option>
                ))}
              </select>
              <input
                type="search"
                value={playerQuery}
                onChange={e => setPlayerQuery(e.target.value)}
                placeholder="Search player or filename..."
                className="h-9 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-xs"
                aria-label="Search review queue"
              />
              <select value={gender} onChange={e => setGender(e.target.value)} className="h-9 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-xs" aria-label="Filter queue gender">
                <option value="all">All genders</option>
                <option value="men">Men</option>
                <option value="women">Women</option>
              </select>
              <select value={integrity} onChange={e => setIntegrity(e.target.value)} className="h-9 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-xs" aria-label="Filter queue integrity">
                <option value="all">All integrity</option>
                <option value="valid">Valid</option>
                <option value="duplicate">Duplicate</option>
                <option value="corrupt">Corrupt</option>
                <option value="unsupported_format">Unsupported (.gif)</option>
              </select>
              <select value={statusFilter} onChange={e => setStatusFilter(e.target.value)} className="h-9 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-xs" aria-label="Filter review status">
                <option value="all">All statuses</option>
                <option value="Pending">Pending</option>
                <option value="Approved">Approved</option>
                <option value="Rejected">Rejected</option>
                <option value="Uncertain">Uncertain</option>
              </select>
            </div>
            <span className="text-[11px] text-[var(--muted)]">Keys in preview: A approve · R reject · U uncertain · ←/→ nav</span>
          </div>

          {selectedIds.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center gap-2 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] p-2.5 text-xs">
              <strong>{selectedIds.length} selected</strong>
              {selectedPlayers.size > 1 ? (
                <span className="pill danger">Mixed players selected — batch review blocked</span>
              ) : (
                <>
                  <button className="secondary-button" onClick={() => submitBatch('Approved')}>Batch Approve</button>
                  <button className="secondary-button" onClick={() => submitBatch('Uncertain')}>Batch Uncertain</button>
                  <button className="secondary-button" onClick={() => submitBatch('Rejected')}>Batch Reject</button>
                </>
              )}
              <button className="icon-button ml-auto" onClick={() => setSelectedIds([])} aria-label="Clear selection"><X size={14} /></button>
            </div>
          )}

          <div className="mt-4 grid gap-3 sm:grid-cols-2 md:grid-cols-3 xl:grid-cols-4">
            {items.map((item, idx) => (
              <div key={item.item_id} className="rounded-lg border border-[var(--border)] bg-[var(--surface-2)] overflow-hidden flex flex-col">
                <button
                  className="relative h-36 w-full bg-[#0d1016] overflow-hidden cursor-pointer border-0 p-0"
                  onClick={() => setPreviewIdx(idx)}
                  aria-label={`Preview ${item.item_id}`}
                >
                  <img src={imageUrl(item.item_id, true)} alt={item.display_name} className="h-full w-full object-contain" loading="lazy" />
                  {item.duplicate_group_id && (
                    <span className="pill danger absolute top-1.5 right-1.5">Dup</span>
                  )}
                </button>
                <div className="p-2.5 flex-1 flex flex-col gap-1.5">
                  <div className="flex items-start gap-2">
                    <input
                      type="checkbox"
                      checked={selectedIds.includes(item.item_id)}
                      onChange={() => toggleSelect(item.item_id)}
                      aria-label={`Select ${item.item_id}`}
                    />
                    <div className="min-w-0">
                      <div className="font-medium text-xs truncate">{item.display_name}</div>
                      <div className="text-[10px] text-[var(--muted)] truncate">{item.item_id}</div>
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-1 text-[10px]">
                    <span className="pill">{item.gender_category}</span>
                    <span className="pill">{item.integrity_status}</span>
                    <span className={item.review_status === 'Approved' ? 'pill success' : item.review_status === 'Rejected' ? 'pill danger' : 'pill warning'}>
                      {item.review_status}
                    </span>
                  </div>
                  <div className="mt-auto pt-1 flex gap-1">
                    <button className="icon-button flex-1" title="Approve" aria-label={`Approve ${item.item_id}`} onClick={() => submitDecision(item, 'Approved')}><CheckCircle2 size={14} className="text-emerald-600" /></button>
                    <button className="icon-button flex-1" title="Uncertain" aria-label={`Mark uncertain ${item.item_id}`} onClick={() => submitDecision(item, 'Uncertain')}><HelpCircle size={14} className="text-amber-600" /></button>
                    <button className="icon-button flex-1" title="Reject" aria-label={`Reject ${item.item_id}`} onClick={() => submitDecision(item, 'Rejected')}><XCircle size={14} className="text-rose-600" /></button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {tab === 'duplicates' && dups && (
        <section className="card mt-4">
          <div className="section-heading flex-wrap gap-3">
            <div>
              <div className="metric-label">Exact SHA-256 duplicate review</div>
              <h2 className="mt-1">{dups.total} group(s) shown · {dups.summary.unresolved_cross_identity_groups} unresolved cross-identity conflicts</h2>
            </div>
            <label className="flex items-center gap-2 text-xs">
              <input type="checkbox" checked={crossOnly} onChange={e => setCrossOnly(e.target.checked)} />
              Cross-identity only
            </label>
          </div>
          <div className="mt-4 space-y-4">
            {dups.groups.map(group => (
              <div key={group.group_id} className="rounded-lg border border-[var(--border)] bg-[var(--surface-2)] p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <strong className="text-xs font-mono">{group.group_id}</strong>
                    {group.cross_gender && <span className="pill danger">Cross-gender collision</span>}
                    {group.cross_identity && !group.cross_gender && <span className="pill danger">Cross-identity</span>}
                    <span className={group.resolved ? 'pill success' : 'pill warning'}>{formatStatus(group.resolution_status)}</span>
                    {group.blocks_training && <span className="text-[11px] text-[var(--danger)]">Blocks training</span>}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    <button className="secondary-button" onClick={() => resolveDup(group, 'same_photo')}>Same Photo</button>
                    <button className="secondary-button" onClick={() => resolveDup(group, 'different_photos')}>Different</button>
                    <button className="secondary-button" onClick={() => resolveDup(group, 'exclude')}>Exclude</button>
                    <button className="secondary-button" onClick={() => resolveDup(group, 'unresolved')}>Unresolved</button>
                  </div>
                </div>
                <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  {group.images.map(img => (
                    <div key={img.item_id} className="rounded border border-[var(--border)] bg-[var(--surface)] p-2 flex gap-2.5 items-center">
                      <img src={imageUrl(img.item_id, true)} alt={img.display_name} className="w-16 h-16 object-contain bg-[#0d1016] rounded" loading="lazy" />
                      <div className="min-w-0 text-xs">
                        <div className="font-semibold truncate">{img.display_name}</div>
                        <div className="text-[10px] text-[var(--muted)]">{img.player_id} · {img.gender_category}</div>
                        <div className="text-[10px] text-[var(--muted)] truncate">{img.width}×{img.height} · {img.license_status}</div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {tab === 'readiness' && readiness && (
        <section className="card mt-4">
          <div className="section-heading flex-wrap gap-3">
            <div>
              <div className="metric-label">Gender-aware training eligibility</div>
              <h2 className="mt-1">Minimum approved images required: {readiness.min_approved_images}</h2>
            </div>
            <label className="flex items-center gap-2 text-xs">
              Threshold:
              <input
                type="number"
                min={1}
                max={50}
                value={minApproved}
                onChange={e => setMinApproved(Math.max(1, Number(e.target.value) || 10))}
                className="h-8 w-16 rounded border border-[var(--border)] bg-[var(--surface-2)] px-2 text-xs"
              />
            </label>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Group</th><th>Registered</th><th>Approved Imgs</th><th>Pending Imgs</th><th>Rejected Imgs</th><th>Ready</th><th>Dup Conflicts</th><th>Insufficient</th><th>Missing Imgs</th></tr>
              </thead>
              <tbody>
                {(['men', 'women'] as const).map(g => {
                  const row = readiness.by_gender[g]
                  if (!row) return null
                  return (
                    <tr key={g}>
                      <td className="font-medium capitalize">{g}&apos;s Cricket</td>
                      <td>{row.registered_players}</td>
                      <td>{row.approved_images}</td>
                      <td>{row.pending_images.toLocaleString()}</td>
                      <td>{row.rejected_images}</td>
                      <td><strong>{row.ready_for_training}</strong></td>
                      <td>{row.duplicate_conflicts}</td>
                      <td>{row.insufficient_approved_images}</td>
                      <td>{row.missing_authorized_images}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          {cohort && (
            <div className="mt-5">
              <div className="metric-label">First cohort readiness ({cohort.overall.selected_players} players)</div>
              <p className="mt-1 text-xs text-[var(--muted)]">{cohort.cohort_note}</p>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr><th>Cohort Group</th><th>Selected</th><th>Valid Unique</th><th>Approved</th><th>Pending</th><th>Ready</th></tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td className="font-medium">Men&apos;s Cohort</td>
                      <td>{cohort.by_gender.men?.selected_players ?? 0}</td>
                      <td>{cohort.by_gender.men?.valid_unique_images ?? 0}</td>
                      <td>{cohort.by_gender.men?.approved_images ?? 0}</td>
                      <td>{cohort.by_gender.men?.pending_images ?? 0}</td>
                      <td><strong>{cohort.by_gender.men?.ready_for_training ?? 0}</strong></td>
                    </tr>
                    <tr>
                      <td className="font-medium">Women&apos;s Cohort</td>
                      <td>{cohort.by_gender.women?.selected_players ?? 0}</td>
                      <td>{cohort.by_gender.women?.valid_unique_images ?? 0}</td>
                      <td>{cohort.by_gender.women?.approved_images ?? 0}</td>
                      <td>{cohort.by_gender.women?.pending_images ?? 0}</td>
                      <td><strong>{cohort.by_gender.women?.ready_for_training ?? 0}</strong></td>
                    </tr>
                    <tr>
                      <td className="font-semibold">Overall First Cohort</td>
                      <td>{cohort.overall.selected_players}</td>
                      <td>{(cohort.by_gender.men?.valid_unique_images ?? 0) + (cohort.by_gender.women?.valid_unique_images ?? 0)}</td>
                      <td>{cohort.overall.approved_images}</td>
                      <td>{cohort.overall.pending_images}</td>
                      <td><strong>{cohort.overall.ready_for_training}</strong></td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}

      <div className="notice warning mt-4" role="note">
        <AlertTriangle size={18} className="shrink-0 mt-0.5" />
        <div>
          <strong>Licensing &amp; detector note</strong>
          <p>{summary?.license_notice ?? 'Kaggle CC0 declared; third-party rights unverified.'} Haar detection failures are logged separately and never auto-delete photographs.</p>
        </div>
      </div>

      {activePreview && previewIdx !== null && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" role="dialog" aria-modal="true" aria-label="Image review preview">
          <div className="card max-w-2xl w-full">
            <div className="section-heading">
              <div>
                <div className="metric-label">{activePreview.player_id} · {activePreview.gender_category}</div>
                <h2 className="mt-1">{activePreview.display_name}</h2>
              </div>
              <button className="icon-button" onClick={() => setPreviewIdx(null)} aria-label="Close preview"><X size={16} /></button>
            </div>
            <div className="mt-3 h-[360px] rounded-lg bg-[#0b0d10] flex items-center justify-center overflow-hidden">
              <img src={imageUrl(activePreview.item_id, false)} alt={activePreview.display_name} className="max-h-full max-w-full object-contain" />
            </div>
            <div className="mt-3 text-xs text-[var(--muted)]">
              {activePreview.item_id} · {activePreview.width}×{activePreview.height} · Integrity: <strong>{activePreview.integrity_status}</strong> · License: <strong>{activePreview.license_status}</strong>
            </div>
            <div className="mt-3 flex flex-wrap gap-2 items-center">
              <button className="icon-button" disabled={previewIdx === 0} onClick={() => setPreviewIdx(previewIdx - 1)} aria-label="Previous image"><ChevronLeft size={16} /></button>
              <button className="primary-button" onClick={() => submitDecision(activePreview, 'Approved')}>Approve (A)</button>
              <button className="secondary-button" onClick={() => submitDecision(activePreview, 'Uncertain')}>Uncertain (U)</button>
              <button className="secondary-button" onClick={() => submitDecision(activePreview, 'Rejected')}>Reject (R)</button>
              <button className="icon-button ml-auto" disabled={previewIdx >= items.length - 1} onClick={() => setPreviewIdx(previewIdx + 1)} aria-label="Next image"><ChevronRight size={16} /></button>
            </div>
          </div>
        </div>
      )}
    </>
  )
}
