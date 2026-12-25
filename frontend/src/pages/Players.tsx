import { useEffect, useState } from 'react'
import { isAxiosError } from 'axios'
import { Search, UserPlus, Users, X } from 'lucide-react'
import { api } from '../services/api'

type Player = {
  player_id: string
  full_name: string
  display_name: string
  aliases: string[]
  gender_category: 'men' | 'women' | 'unspecified'
  level: string
  career_status: string
  playing_role: string
  batting_style: string
  bowling_style: string
  teams: string[]
  competitions: string[]
  source_folder: string | null
  source_dataset: string
  license_status: string
  raw_image_count: number
  valid_face_crop_count: number
  unique_image_count: number
  review_status: string
  model_inclusion_status: string
  metadata_verified: boolean
  notes: string
  // v2.0.0 optional backward-compatible fields
  homonym_disambiguator?: string | null
  participation_categories?: string[]
  career_span?: { start_year: number | null; end_year: number | null; verified: boolean }
  metadata_sources?: { url?: string | null; source_type?: string }[]
  provenance?: { verification_status?: string; source_type?: string; attribution?: string | null }
  metadata_status?: string
  image_review_status?: string
  dataset_eligibility_status?: string
  index_status?: string
  evaluation_status?: string
  record_version?: number
}

type PlayersResponse = {
  schema_version?: string
  total: number
  limit: number
  offset: number
  items: Player[]
  registry_summary: {
    total_registered: number
    by_gender: Record<string, { registered: number; with_images: number; included_in_v1_model: number; raw_images: number }>
  }
}

function formatLabel(value: string): string {
  return value.replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase())
}

function inclusionBadgeClass(status: string): string {
  if (status === 'included_v1') return 'pill success'
  if (status === 'awaiting_images' || status === 'insufficient_data') return 'pill warning'
  return 'pill'
}

export default function Players() {
  const [query, setQuery] = useState('')
  const [gender, setGender] = useState('all')
  const [status, setStatus] = useState('all')
  const [level, setLevel] = useState('all')
  const [modelStatus, setModelStatus] = useState('all')
  const [metadataStatus, setMetadataStatus] = useState('all')
  const [eligibilityStatus, setEligibilityStatus] = useState('all')
  const [refreshTick, setRefreshTick] = useState(0)
  const [offset, setOffset] = useState(0)
  const [data, setData] = useState<PlayersResponse | null>(null)
  const [selected, setSelected] = useState<Player | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [showAdd, setShowAdd] = useState(false)
  const [newName, setNewName] = useState('')
  const [newGender, setNewGender] = useState<'men' | 'women'>('women')
  const [newStatus, setNewStatus] = useState('emerging')
  const [addError, setAddError] = useState('')

  const limit = 24

  useEffect(() => {
    let active = true
    api.get<PlayersResponse>('/api/players', {
      params: {
        q: query,
        gender,
        status,
        level,
        model_status: modelStatus,
        metadata_status: metadataStatus,
        eligibility_status: eligibilityStatus,
        limit,
        offset,
      },
    })
      .then(res => {
        if (active) {
          setData(res.data)
          setError('')
        }
      })
      .catch(() => {
        if (active) setError('Could not load player registry from backend.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => { active = false }
  }, [query, gender, status, level, modelStatus, metadataStatus, eligibilityStatus, offset, refreshTick])

  const submitNewPlayer = async (e: React.FormEvent) => {
    e.preventDefault()
    setAddError('')
    try {
      await api.post('/api/players', {
        full_name: newName,
        gender_category: newGender,
        career_status: newStatus,
        level: 'unverified',
      })
      setNewName('')
      setShowAdd(false)
      setOffset(0)
      setRefreshTick(t => t + 1)
    } catch (err: unknown) {
      const detail = isAxiosError(err) ? err.response?.data?.detail : undefined
      setAddError(typeof detail === 'string' ? detail : 'Could not register player.')
    }
  }

  const summary = data?.registry_summary

  return (
    <>
      <div className="page-header flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="eyebrow">Registry</div>
          <h1>Player Explorer</h1>
          <p>Browse all registered Indian men&apos;s and women&apos;s cricketers, filter metadata, and inspect dataset readiness.</p>
        </div>
        <button className="primary-button" onClick={() => setShowAdd(v => !v)}>
          <UserPlus size={16} />{showAdd ? 'Close form' : 'Register player'}
        </button>
      </div>

      {summary && (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <section className="card">
            <div className="metric-label">Total registered</div>
            <div className="mt-2 text-2xl font-semibold">{summary.total_registered}</div>
            <div className="mt-1 text-xs text-[var(--muted)]">Stable ID-keyed entries</div>
          </section>
          <section className="card">
            <div className="metric-label">Men&apos;s cricket</div>
            <div className="mt-2 text-2xl font-semibold">{summary.by_gender?.men?.registered ?? 0}</div>
            <div className="mt-1 text-xs text-[var(--muted)]">
              {summary.by_gender?.men?.included_in_v1_model ?? 0} in v1 model · {summary.by_gender?.men?.raw_images ?? 0} raw imgs
            </div>
          </section>
          <section className="card">
            <div className="metric-label">Women&apos;s cricket</div>
            <div className="mt-2 text-2xl font-semibold">{summary.by_gender?.women?.registered ?? 0}</div>
            <div className="mt-1 text-xs text-[var(--muted)]">
              {summary.by_gender?.women?.included_in_v1_model ?? 0} in v1 model · {summary.by_gender?.women?.raw_images ?? 0} raw imgs
            </div>
          </section>
          <section className="card">
            <div className="metric-label">Showing matches</div>
            <div className="mt-2 text-2xl font-semibold">{data?.total ?? 0}</div>
            <div className="mt-1 text-xs text-[var(--muted)]">Filtered across registry</div>
          </section>
        </div>
      )}

      {showAdd && (
        <section className="card mt-4">
          <div className="metric-label">Add new identity (duplicate-checked)</div>
          <form className="mt-3 grid gap-3 sm:grid-cols-[1.5fr_.8fr_.8fr_auto]" onSubmit={submitNewPlayer}>
            <input
              type="text"
              required
              minLength={2}
              placeholder="Full name (e.g. Deepti Sharma)"
              value={newName}
              onChange={e => setNewName(e.target.value)}
              className="h-10 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-sm"
              aria-label="Player full name"
            />
            <select value={newGender} onChange={e => setNewGender(e.target.value as 'men' | 'women')} className="h-10 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-sm" aria-label="Gender category">
              <option value="women">Women</option>
              <option value="men">Men</option>
            </select>
            <select value={newStatus} onChange={e => setNewStatus(e.target.value)} className="h-10 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-sm" aria-label="Career status">
              <option value="emerging">Emerging</option>
              <option value="active">Active</option>
              <option value="retired">Retired</option>
              <option value="historical">Historical</option>
              <option value="unverified">Unverified</option>
            </select>
            <button type="submit" className="primary-button">Save player</button>
          </form>
          {addError && <div className="error-banner" role="alert">{addError}</div>}
        </section>
      )}

      <section className="card mt-4">
        <div className="grid gap-3 md:grid-cols-5">
          <label className="relative md:col-span-2 flex items-center">
            <Search size={15} className="absolute left-3 text-[var(--muted)]" aria-hidden="true" />
            <input
              type="search"
              placeholder="Search name, alias, or ID..."
              value={query}
              onChange={e => { setQuery(e.target.value); setOffset(0) }}
              className="h-10 w-full rounded-lg border border-[var(--border)] bg-[var(--surface-2)] pl-9 pr-3 text-sm"
              aria-label="Search players"
            />
          </label>
          <select value={gender} onChange={e => { setGender(e.target.value); setOffset(0) }} className="h-10 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-sm" aria-label="Filter gender">
            <option value="all">All genders</option>
            <option value="men">Men&apos;s cricket</option>
            <option value="women">Women&apos;s cricket</option>
          </select>
          <select value={status} onChange={e => { setStatus(e.target.value); setOffset(0) }} className="h-10 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-sm" aria-label="Filter career status">
            <option value="all">All career statuses</option>
            <option value="active">Active</option>
            <option value="retired">Retired</option>
            <option value="historical">Historical</option>
            <option value="emerging">Emerging</option>
            <option value="unverified">Unverified</option>
          </select>
          <select value={modelStatus} onChange={e => { setModelStatus(e.target.value); setOffset(0) }} className="h-10 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-sm" aria-label="Filter model status">
            <option value="all">All model statuses</option>
            <option value="included_v1">Included in v1</option>
            <option value="unknown_calibration">Unknown calibration</option>
            <option value="unknown_test">Unknown test</option>
            <option value="registered_not_trained">Registered (not trained)</option>
            <option value="awaiting_images">Awaiting images</option>
            <option value="insufficient_data">Insufficient data</option>
          </select>
        </div>
        <div className="mt-3 flex flex-wrap gap-2 items-center">
          <select value={level} onChange={e => { setLevel(e.target.value); setOffset(0) }} className="h-9 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-xs" aria-label="Filter level">
            <option value="all">All levels</option>
            <option value="international">International</option>
            <option value="domestic">Domestic</option>
            <option value="unverified">Unverified level</option>
          </select>
          <select value={metadataStatus} onChange={e => { setMetadataStatus(e.target.value); setOffset(0) }} className="h-9 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-xs" aria-label="Filter metadata status">
            <option value="all">All metadata statuses</option>
            <option value="metadata_verified">Metadata verified</option>
            <option value="unverified">Unverified</option>
            <option value="candidate">Candidate</option>
            <option value="needs_review">Needs review</option>
          </select>
          <select value={eligibilityStatus} onChange={e => { setEligibilityStatus(e.target.value); setOffset(0) }} className="h-9 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-xs" aria-label="Filter eligibility status">
            <option value="all">All eligibility statuses</option>
            <option value="not_eligible">Not eligible</option>
            <option value="duplicate_conflict">Duplicate conflict</option>
            <option value="insufficient_data">Insufficient data</option>
            <option value="dataset_eligible">Dataset eligible</option>
          </select>
          {data?.schema_version && <span className="pill">Schema v{data.schema_version}</span>}
          <span className="text-xs text-[var(--muted)] ml-auto">
            Click a player row to inspect metadata &amp; provenance
          </span>
        </div>

        {error && <div className="error-banner" role="alert">{error}</div>}
        {loading && <div className="empty-state"><div className="loader" /><p>Loading registry...</p></div>}

        {!loading && data && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Player</th>
                  <th>Group</th>
                  <th>Career</th>
                  <th>Raw / Unique</th>
                  <th>Review</th>
                  <th>Model status</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map(player => (
                  <tr
                    key={player.player_id}
                    onClick={() => setSelected(player)}
                    className="cursor-pointer hover:bg-[var(--surface-2)]"
                  >
                    <td>
                      <div className="font-medium">{player.display_name}</div>
                      <div className="text-[11px] text-[var(--muted)]">{player.player_id}</div>
                    </td>
                    <td>{formatLabel(player.gender_category)}</td>
                    <td>{formatLabel(player.career_status)}</td>
                    <td>{player.raw_image_count} / {player.unique_image_count}</td>
                    <td><span className="pill warning">{player.review_status}</span></td>
                    <td><span className={inclusionBadgeClass(player.model_inclusion_status)}>{formatLabel(player.model_inclusion_status)}</span></td>
                  </tr>
                ))}
                {data.items.length === 0 && (
                  <tr>
                    <td colSpan={6} className="text-center text-sm text-[var(--muted)] py-8">
                      <Users size={20} className="inline mr-2" />No players match these filters.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}

        {data && data.total > limit && (
          <div className="mt-4 flex items-center justify-between text-xs">
            <span className="text-[var(--muted)]">
              Showing {offset + 1}–{Math.min(offset + limit, data.total)} of {data.total}
            </span>
            <div className="flex gap-2">
              <button className="secondary-button" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - limit))}>Previous</button>
              <button className="secondary-button" disabled={offset + limit >= data.total} onClick={() => setOffset(offset + limit)}>Next</button>
            </div>
          </div>
        )}
      </section>

      {selected && (
        <section className="card mt-4" aria-live="polite">
          <div className="section-heading">
            <div>
              <div className="metric-label">Player details · {selected.player_id}</div>
              <h2 className="mt-1">{selected.display_name}</h2>
            </div>
            <button className="icon-button" onClick={() => setSelected(null)} aria-label="Close player details"><X size={16} /></button>
          </div>
          <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4 text-sm">
            <div><span className="text-[var(--muted)] text-xs block">Gender</span><strong>{formatLabel(selected.gender_category)}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Level / Status</span><strong>{formatLabel(selected.level)} · {formatLabel(selected.career_status)}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Role</span><strong>{formatLabel(selected.playing_role)}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Batting / Bowling</span><strong>{formatLabel(selected.batting_style)} / {formatLabel(selected.bowling_style)}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Competitions</span><strong>{selected.competitions.length ? selected.competitions.join(', ') : 'Unverified'}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Teams</span><strong>{selected.teams.length ? selected.teams.join(', ') : 'Unverified'}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Aliases</span><strong>{selected.aliases.length ? selected.aliases.join(', ') : 'None'}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">License status</span><strong>{formatLabel(selected.license_status)}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Participation</span><strong>{selected.participation_categories?.length ? selected.participation_categories.map(formatLabel).join(', ') : 'Unverified'}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Career span</span><strong>{selected.career_span?.start_year || selected.career_span?.end_year ? `${selected.career_span?.start_year ?? '?'}–${selected.career_span?.end_year ?? 'present'}` : 'Unavailable'}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Homonym disambiguator</span><strong>{selected.homonym_disambiguator || 'None'}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Record version</span><strong>v{selected.record_version ?? 1}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Metadata / Image review</span><strong>{formatLabel(selected.metadata_status ?? (selected.metadata_verified ? 'metadata_verified' : 'unverified'))} · {formatLabel(selected.image_review_status ?? 'image_review_pending')}</strong></div>
            <div><span className="text-[var(--muted)] text-xs block">Eligibility / Index / Eval</span><strong>{formatLabel(selected.dataset_eligibility_status ?? 'not_eligible')} · {formatLabel(selected.index_status ?? 'not_indexed')} · {formatLabel(selected.evaluation_status ?? 'not_evaluated')}</strong></div>
          </div>
          {selected.notes && <p className="mt-3 text-xs text-[var(--muted)]">{selected.notes}</p>}
        </section>
      )}
    </>
  )
}
