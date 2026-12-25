import { useEffect, useMemo, useState } from 'react'
import { isAxiosError } from 'axios'
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  ExternalLink,
  RefreshCw,
  Search,
  ShieldAlert,
  UserCheck,
  X,
} from 'lucide-react'
import { api } from '../services/api'
import type {
  CandidatesResponse,
  MetadataProposal,
  MetadataProposalsResponse,
  ReviewDecision,
} from '../types/metadataReview'

const DECISION_LABELS: Record<ReviewDecision, string> = {
  approve_all: 'Approve all proposed fields',
  approve_selected: 'Approve selected fields only',
  partially_verified: 'Mark partially verified',
  conflicting_sources: 'Mark conflicting sources',
  reject: 'Reject proposal',
  unresolved: 'Leave unresolved',
}

function formatLabel(value: string): string {
  return value.replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase())
}

function formatValue(val: unknown): string {
  if (val === null || val === undefined || val === '') return 'null / empty'
  if (Array.isArray(val)) return val.length ? val.join(', ') : '[]'
  if (typeof val === 'object') {
    const obj = val as Record<string, unknown>
    if ('start_year' in obj && 'end_year' in obj) {
      return `${obj.start_year ?? 'null'} – ${obj.end_year ?? 'present'} (${obj.verified ? 'verified' : 'unverified'})`
    }
    return JSON.stringify(val)
  }
  return String(val)
}

function valuesEqual(a: unknown, b: unknown): boolean {
  return JSON.stringify(a ?? null) === JSON.stringify(b ?? null)
}

function researchPillClass(status: string): string {
  if (status === 'verified') return 'pill success'
  if (status === 'conflicting_sources') return 'pill danger'
  if (status === 'partially_verified' || status === 'insufficient_evidence') return 'pill warning'
  return 'pill'
}

function approvalPillClass(decision: string): string {
  if (decision === 'approve_all') return 'pill success'
  if (decision === 'reject' || decision === 'conflicting_sources') return 'pill danger'
  if (decision === 'approve_selected' || decision === 'partially_verified') return 'pill warning'
  return 'pill'
}

function evidenceSummary(proposal: MetadataProposal): { label: string; className: string } {
  const sources = proposal.sources || []
  if (sources.length === 0) return { label: 'No source', className: 'pill danger' }
  if (proposal.conflicts.length > 0 || proposal.verification_status === 'conflicting_sources') {
    return { label: 'Conflicting sources', className: 'pill danger' }
  }
  const hasUrl = sources.some(s => Boolean(s.source_url))
  if (hasUrl && sources.length > 1) return { label: 'Multiple supporting sources (URL present)', className: 'pill success' }
  if (hasUrl) return { label: 'Direct source URL', className: 'pill success' }
  if (sources.length > 1) return { label: 'Multiple sources (publisher name only)', className: 'pill warning' }
  return { label: 'Publisher name only', className: 'pill warning' }
}

export default function MetadataReview() {
  const [activeTab, setActiveTab] = useState<'proposals' | 'candidates'>('proposals')

  // Filters
  const [query, setQuery] = useState('')
  const [gender, setGender] = useState('all')
  const [researchStatus, setResearchStatus] = useState('all')
  const [approvalStatus, setApprovalStatus] = useState('all')
  const [sourceFilter, setSourceFilter] = useState('all')
  const [conflictFilter, setConflictFilter] = useState('all')
  const [sortBy, setSortBy] = useState<'priority' | 'name'>('priority')
  const [refreshTick, setRefreshTick] = useState(0)

  // Data
  const [data, setData] = useState<MetadataProposalsResponse | null>(null)
  const [candidatesData, setCandidatesData] = useState<CandidatesResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [candidatesError, setCandidatesError] = useState('')
  const [selectedPlayerId, setSelectedPlayerId] = useState<string | null>(null)

  // Review state (notes preserved across decision switches; fields never pre-selected)
  const [reviewer, setReviewer] = useState('')
  const [decision, setDecision] = useState<ReviewDecision>('unresolved')
  const [selectedFields, setSelectedFields] = useState<string[]>([])
  const [notes, setNotes] = useState('')
  const [formError, setFormError] = useState('')
  const [submitSuccess, setSubmitSuccess] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [confirmOpen, setConfirmOpen] = useState(false)

  useEffect(() => {
    let active = true
    api.get<MetadataProposalsResponse>('/api/registry/metadata-proposals', {
      params: {
        q: query,
        gender,
        verification_status: researchStatus,
        decision: approvalStatus,
        has_source_url: sourceFilter,
        has_conflicts: conflictFilter,
        sort: sortBy,
      },
    })
      .then(res => {
        if (!active) return
        setData(res.data)
        setError('')
        setSelectedPlayerId(prev => {
          if (prev && res.data.items.some(i => i.player_id === prev)) return prev
          return res.data.items[0]?.player_id ?? null
        })
      })
      .catch(() => {
        if (active) setError('Could not load metadata proposals from backend.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => { active = false }
  }, [query, gender, researchStatus, approvalStatus, sourceFilter, conflictFilter, sortBy, refreshTick])

  useEffect(() => {
    if (activeTab !== 'candidates' || candidatesData) return
    let active = true
    api.get<CandidatesResponse>('/api/registry/candidates')
      .then(res => {
        if (active) {
          setCandidatesData(res.data)
          setCandidatesError('')
        }
      })
      .catch(() => {
        if (active) setCandidatesError('Could not load new-player candidates from backend.')
      })
    return () => { active = false }
  }, [activeTab, candidatesData])

  const selectedProposal = useMemo(
    () => data?.items.find(i => i.player_id === selectedPlayerId) ?? null,
    [data, selectedPlayerId],
  )

  const handleSelectProposal = (playerId: string) => {
    setSelectedPlayerId(playerId)
    setSelectedFields([])
    setDecision('unresolved')
    setFormError('')
    setSubmitSuccess('')
    setConfirmOpen(false)
  }

  const toggleField = (field: string) => {
    setSelectedFields(prev =>
      prev.includes(field) ? prev.filter(f => f !== field) : [...prev, field],
    )
  }

  const proposedFieldKeys = useMemo(
    () => (selectedProposal ? Object.keys(selectedProposal.proposed_fields) : []),
    [selectedProposal],
  )
  const fieldsToModify = useMemo(() => {
    if (!selectedProposal) return []
    if (decision === 'approve_all') return proposedFieldKeys
    if (decision === 'approve_selected' || decision === 'partially_verified') return selectedFields
    return []
  }, [selectedProposal, decision, proposedFieldKeys, selectedFields])

  const fieldsUnchanged = useMemo(
    () => proposedFieldKeys.filter(k => !fieldsToModify.includes(k)),
    [proposedFieldKeys, fieldsToModify],
  )

  const hasDirectUrl = Boolean(selectedProposal?.sources?.some(s => Boolean(s.source_url)))

  const validateBeforeConfirm = (): string | null => {
    if (!selectedProposal) return 'Select a proposal first.'
    if (!reviewer.trim()) return 'Reviewer identity is required (do not use a hardcoded name).'
    if (decision === 'approve_selected' && selectedFields.length === 0) {
      return 'Select at least one field to approve.'
    }
    if (decision === 'partially_verified' && selectedFields.length === 0) {
      return 'Select the verified fields to retain; unselected fields remain unresolved.'
    }
    if (decision === 'reject' && !notes.trim()) {
      return 'An explicit rejection reason is required in Reviewer Notes.'
    }
    if (decision === 'conflicting_sources' && !notes.trim()) {
      return 'Reviewer notes explaining the unresolved conflict are required.'
    }
    return null
  }

  const handleOpenConfirm = () => {
    setSubmitSuccess('')
    const validationErr = validateBeforeConfirm()
    if (validationErr) {
      setFormError(validationErr)
      return
    }
    setFormError('')
    setConfirmOpen(true)
  }

  const handleSubmitDecision = async () => {
    if (!selectedProposal || submitting) return
    setSubmitting(true)
    setFormError('')
    setSubmitSuccess('')
    try {
      const payload: Record<string, unknown> = {
        decision,
        reviewer: reviewer.trim(),
        notes: notes.trim(),
        expected_record_version: selectedProposal.current_record?.record_version,
      }
      if (decision === 'approve_selected' || decision === 'partially_verified') {
        payload.selected_fields = selectedFields
      }
      const res = await api.post(
        `/api/registry/metadata-proposals/${encodeURIComponent(selectedProposal.player_id)}/review`,
        payload,
      )
      setConfirmOpen(false)
      setSelectedFields([])
      setSubmitSuccess(
        `Saved "${decision}" for ${selectedProposal.display_name} (record v${res.data.record_version}).`,
      )
      setRefreshTick(t => t + 1)
    } catch (err: unknown) {
      setConfirmOpen(false)
      const detail = isAxiosError(err) ? err.response?.data?.detail : undefined
      setFormError(typeof detail === 'string' ? detail : 'Review submission failed. No changes were assumed.')
    } finally {
      setSubmitting(false)
    }
  }

  const metrics = data?.metrics

  return (
    <>
      <div className="page-header flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="eyebrow">Governance · Phase 2.4.1</div>
          <h1>Metadata Review</h1>
          <p>
            Inspect researched metadata proposals against live registry values and submit explicit individual human decisions.
          </p>
        </div>
        <button
          type="button"
          className="secondary-button"
          onClick={() => setRefreshTick(t => t + 1)}
          disabled={loading}
        >
          <RefreshCw size={15} /> Refresh
        </button>
      </div>

      <div className="notice warning" role="note">
        <ShieldAlert size={18} className="shrink-0 mt-0.5" />
        <div>
          <strong>Research status is not production approval</strong>
          <p>
            A proposal marked &ldquo;Verified&rdquo; reflects research findings only and has <strong>not</strong> modified the production registry.
            Only an explicit individual human decision updates <code>players.json</code>. Metadata approval never approves images or training eligibility.
          </p>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap gap-2" role="tablist" aria-label="Metadata review sections">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'proposals'}
          className={activeTab === 'proposals' ? 'primary-button' : 'secondary-button'}
          onClick={() => setActiveTab('proposals')}
        >
          <ClipboardCheck size={16} /> Existing-player proposals {metrics ? `(${metrics.total_proposals})` : ''}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'candidates'}
          className={activeTab === 'candidates' ? 'primary-button' : 'secondary-button'}
          onClick={() => setActiveTab('candidates')}
        >
          <UserCheck size={16} /> New-player candidates (read-only) {candidatesData ? `(${candidatesData.total})` : ''}
        </button>
      </div>

      {activeTab === 'proposals' && (
        <>
          {metrics && (
            <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
              <section className="card">
                <div className="metric-label">Total proposals</div>
                <div className="mt-1 text-2xl font-semibold">{metrics.total_proposals}</div>
              </section>
              <section className="card">
                <div className="metric-label">Awaiting review</div>
                <div className="mt-1 text-2xl font-semibold">{metrics.awaiting_human_review}</div>
              </section>
              <section className="card">
                <div className="metric-label">Research: verified</div>
                <div className="mt-1 text-2xl font-semibold">{metrics.by_verification_status.verified ?? 0}</div>
              </section>
              <section className="card">
                <div className="metric-label">Research: partial</div>
                <div className="mt-1 text-2xl font-semibold">{metrics.by_verification_status.partially_verified ?? 0}</div>
              </section>
              <section className="card">
                <div className="metric-label">With direct URL</div>
                <div className="mt-1 text-2xl font-semibold">{metrics.with_direct_source_url}</div>
              </section>
              <section className="card">
                <div className="metric-label">Missing URL</div>
                <div className="mt-1 text-2xl font-semibold">{metrics.without_direct_source_url}</div>
              </section>
              <section className="card">
                <div className="metric-label">With conflicts</div>
                <div className="mt-1 text-2xl font-semibold">{metrics.with_conflicts}</div>
              </section>
            </div>
          )}

          {metrics && (
            <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-[var(--muted)]">
              <span className="font-semibold text-[var(--text)]">Human decisions:</span>
              {Object.entries(metrics.by_decision).map(([dec, count]) => (
                <span key={dec} className={approvalPillClass(dec)}>
                  {formatLabel(dec)}: {count}
                </span>
              ))}
            </div>
          )}

          <section className="card mt-4">
            <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
              <label className="flex items-center gap-2 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 py-2 text-sm xl:col-span-2">
                <Search size={15} className="text-[var(--muted)] shrink-0" />
                <input
                  aria-label="Search proposals by player name"
                  className="w-full bg-transparent outline-none"
                  placeholder="Search player name or ID..."
                  value={query}
                  onChange={e => setQuery(e.target.value)}
                />
              </label>
              <select aria-label="Filter by gender" className="rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 py-2 text-sm" value={gender} onChange={e => setGender(e.target.value)}>
                <option value="all">All genders</option>
                <option value="women">Women</option>
                <option value="men">Men</option>
              </select>
              <select aria-label="Filter by research status" className="rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 py-2 text-sm" value={researchStatus} onChange={e => setResearchStatus(e.target.value)}>
                <option value="all">All research statuses</option>
                <option value="verified">Research: Verified</option>
                <option value="partially_verified">Research: Partially Verified</option>
                <option value="conflicting_sources">Research: Conflicting</option>
                <option value="unverified">Research: Unverified</option>
              </select>
              <select aria-label="Filter by human approval status" className="rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 py-2 text-sm" value={approvalStatus} onChange={e => setApprovalStatus(e.target.value)}>
                <option value="all">All approval statuses</option>
                <option value="pending_human_approval">Pending human approval</option>
                <option value="unresolved">Unresolved</option>
                <option value="approve_all">Approved all</option>
                <option value="approve_selected">Approved selected</option>
                <option value="partially_verified">Marked partial</option>
                <option value="conflicting_sources">Marked conflict</option>
                <option value="reject">Rejected</option>
              </select>
              <select aria-label="Filter by source URL completeness" className="rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 py-2 text-sm" value={sourceFilter} onChange={e => setSourceFilter(e.target.value)}>
                <option value="all">All sources</option>
                <option value="yes">Has direct URL</option>
                <option value="no">Missing source URL</option>
              </select>
              <select aria-label="Filter by conflicts" className="rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 py-2 text-sm" value={conflictFilter} onChange={e => setConflictFilter(e.target.value)}>
                <option value="all">Conflict: All</option>
                <option value="yes">Has conflicts</option>
                <option value="no">No conflicts</option>
              </select>
            </div>
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--muted)]">
              <span>Showing {data?.total ?? 0} matching proposals</span>
              <label className="flex items-center gap-2">
                <span>Sort:</span>
                <select aria-label="Sort proposals" className="rounded border border-[var(--border)] bg-[var(--surface-2)] px-2 py-1 text-xs" value={sortBy} onChange={e => setSortBy(e.target.value as 'priority' | 'name')}>
                  <option value="priority">Pending &amp; priority first</option>
                  <option value="name">Player name (A–Z)</option>
                </select>
              </label>
            </div>
          </section>

          {error && <div className="error-banner" role="alert">{error}</div>}

          {loading ? (
            <div className="empty-state"><div className="loader" /><p>Loading metadata proposals...</p></div>
          ) : !data || data.items.length === 0 ? (
            <div className="empty-state"><p>No metadata proposals match the active filters.</p></div>
          ) : (
            <div className="mt-4 grid gap-4 lg:grid-cols-12">
              <aside className="card lg:col-span-4 max-h-[760px] overflow-y-auto space-y-2" aria-label="Proposal list">
                {data.items.map(item => {
                  const isSelected = item.player_id === selectedPlayerId
                  const itemHasUrl = item.sources.some(s => Boolean(s.source_url))
                  return (
                    <button
                      key={item.player_id}
                      type="button"
                      onClick={() => handleSelectProposal(item.player_id)}
                      aria-current={isSelected ? 'true' : undefined}
                      className={`w-full rounded-lg border p-3 text-left transition ${
                        isSelected
                          ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                          : 'border-[var(--border)] bg-[var(--surface-2)] hover:border-[var(--accent)]'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <div className="text-sm font-semibold">{item.display_name}</div>
                          <div className="text-[11px] text-[var(--muted)]">{item.player_id} · {formatLabel(item.gender_category)}</div>
                        </div>
                        <span className={approvalPillClass(item.decision)}>
                          {item.decision === 'pending_human_approval' ? 'Pending' : formatLabel(item.decision)}
                        </span>
                      </div>
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        <span className={researchPillClass(item.verification_status)}>
                          Research: {formatLabel(item.verification_status)}
                        </span>
                        {!itemHasUrl && <span className="pill warning">No URL</span>}
                        {item.conflicts.length > 0 && <span className="pill danger">Conflict</span>}
                      </div>
                    </button>
                  )
                })}
              </aside>

              {selectedProposal && (
                <div className="lg:col-span-8 space-y-4">
                  <section className="card">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div>
                        <div className="eyebrow">Selected proposal</div>
                        <h2 className="text-xl font-semibold">{selectedProposal.display_name}</h2>
                        <div className="mt-1 text-xs text-[var(--muted)]">
                          ID: <code>{selectedProposal.player_id}</code> · Gender: {formatLabel(selectedProposal.gender_category)} ·
                          Level: {formatLabel(selectedProposal.current_record?.level ?? 'unverified')} ·
                          Current status: <strong>{formatLabel(selectedProposal.current_record?.metadata_status ?? 'unverified')}</strong> ·
                          Record version: <strong>v{selectedProposal.current_record?.record_version ?? '?'}</strong>
                        </div>
                      </div>
                      <div className="flex flex-wrap gap-2">
                        <span className={researchPillClass(selectedProposal.verification_status)}>
                          Research finding: {formatLabel(selectedProposal.verification_status)}
                        </span>
                        <span className={approvalPillClass(selectedProposal.decision)}>
                          Human approval: {formatLabel(selectedProposal.decision)}
                        </span>
                      </div>
                    </div>

                    {selectedProposal.conflicts.length > 0 && (
                      <div className="notice danger mt-4" role="alert">
                        <AlertTriangle size={18} className="shrink-0 mt-0.5" />
                        <div>
                          <strong>Unresolved source conflict(s)</strong>
                          <ul className="mt-1 list-disc pl-5 text-xs space-y-1">
                            {selectedProposal.conflicts.map(c => <li key={c}>{c}</li>)}
                          </ul>
                        </div>
                      </div>
                    )}

                    {!hasDirectUrl && (
                      <div className="notice warning mt-4" role="note">
                        <AlertTriangle size={18} className="shrink-0 mt-0.5" />
                        <div>
                          <strong>Source URL missing — independent source verification required.</strong>
                          <p className="text-xs mt-0.5">
                            No directly inspectable URL is stored for this proposal. A publisher name alone is not treated as a verified URL.
                          </p>
                        </div>
                      </div>
                    )}

                    <div className="mt-4 overflow-x-auto">
                      <table className="w-full text-left text-xs border-collapse">
                        <thead>
                          <tr className="border-b border-[var(--border)] text-[var(--muted)]">
                            <th className="py-2 pr-2">Select</th>
                            <th className="py-2 pr-3">Field</th>
                            <th className="py-2 pr-3">Current registry value</th>
                            <th className="py-2 pr-3">Proposed value (not yet saved)</th>
                            <th className="py-2">Evidence</th>
                          </tr>
                        </thead>
                        <tbody>
                          {proposedFieldKeys.map(field => {
                            const currVal = selectedProposal.current_record
                              ? (selectedProposal.current_record as Record<string, unknown>)[field]
                              : undefined
                            const propVal = selectedProposal.proposed_fields[field]
                            const isSame = valuesEqual(currVal, propVal)
                            const isNew = currVal === null || currVal === undefined || currVal === '' || currVal === 'unverified' || (Array.isArray(currVal) && currVal.length === 0)
                            const ev = evidenceSummary(selectedProposal)
                            const checked = selectedFields.includes(field)
                            const selectable = decision === 'approve_selected' || decision === 'partially_verified'
                            return (
                              <tr
                                key={field}
                                className={`border-b border-[var(--border)] ${
                                  !isSame ? 'bg-[var(--accent-soft)]/40' : ''
                                }`}
                              >
                                <td className="py-2 pr-2 align-top">
                                  <input
                                    type="checkbox"
                                    aria-label={`Select field ${field}`}
                                    disabled={!selectable}
                                    checked={checked}
                                    onChange={() => toggleField(field)}
                                  />
                                </td>
                                <td className="py-2 pr-3 align-top font-semibold whitespace-nowrap">
                                  {formatLabel(field)}
                                  <div className="mt-0.5 text-[10px] font-normal text-[var(--muted)]">
                                    {isSame ? 'Unchanged' : isNew ? 'New value' : 'Changed value'}
                                  </div>
                                </td>
                                <td className="py-2 pr-3 align-top text-[var(--muted)]">{formatValue(currVal)}</td>
                                <td className="py-2 pr-3 align-top font-medium">{formatValue(propVal)}</td>
                                <td className="py-2 align-top">
                                  <span className={ev.className}>{ev.label}</span>
                                </td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                    </div>
                  </section>

                  <section className="card">
                    <h3 className="text-sm font-semibold">Stored evidence &amp; sources ({selectedProposal.sources.length})</h3>
                    {selectedProposal.sources.length === 0 ? (
                      <p className="mt-2 text-xs text-[var(--danger)]">No supporting source attached.</p>
                    ) : (
                      <div className="mt-3 space-y-2">
                        {selectedProposal.sources.map((src, idx) => (
                          <div key={`${src.source_name}-${idx}`} className="rounded-lg border border-[var(--border)] bg-[var(--surface-2)] p-3 text-xs">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-semibold">{src.source_name}</span>
                              <span className="pill">Tier {src.source_tier} · {src.retrieval_date}</span>
                            </div>
                            {src.evidence_note && <p className="mt-1.5 text-[var(--muted)]">{src.evidence_note}</p>}
                            <div className="mt-2">
                              {src.source_url ? (
                                <a
                                  href={src.source_url}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="inline-flex items-center gap-1 text-[var(--accent)] hover:underline break-all"
                                >
                                  <ExternalLink size={12} /> {src.source_url}
                                </a>
                              ) : (
                                <span className="text-[var(--warning)] font-medium">
                                  Source URL missing — independent source verification required.
                                </span>
                              )}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </section>

                  <section className="card">
                    <h3 className="text-sm font-semibold">Submit individual human review decision</h3>
                    <p className="mt-1 text-xs text-[var(--muted)]">
                      This action applies only to <strong>{selectedProposal.display_name}</strong>. There is intentionally no global approve-all action.
                    </p>

                    <div className="mt-4 grid gap-3 sm:grid-cols-2">
                      <label className="text-xs font-medium space-y-1">
                        <span>Reviewer identity (required)</span>
                        <input
                          type="text"
                          aria-label="Reviewer identity"
                          placeholder="Enter your name or reviewer ID"
                          value={reviewer}
                          onChange={e => setReviewer(e.target.value)}
                          className="w-full rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 py-2 text-sm"
                        />
                      </label>
                      <label className="text-xs font-medium space-y-1">
                        <span>Decision</span>
                        <select
                          aria-label="Review decision"
                          value={decision}
                          onChange={e => {
                            const next = e.target.value as ReviewDecision
                            setDecision(next)
                            setFormError('')
                          }}
                          className="w-full rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 py-2 text-sm"
                        >
                          {(Object.keys(DECISION_LABELS) as ReviewDecision[]).map(key => (
                            <option key={key} value={key}>{DECISION_LABELS[key]}</option>
                          ))}
                        </select>
                      </label>
                    </div>

                    {(decision === 'approve_selected' || decision === 'partially_verified') && (
                      <p className="mt-2 text-xs text-[var(--muted)]">
                        Use the checkboxes in the comparison table above. Currently selected: <strong>{selectedFields.length}</strong> field(s). None are pre-selected by default.
                      </p>
                    )}

                    <label className="mt-3 block text-xs font-medium space-y-1">
                      <span>
                        Reviewer notes
                        {(decision === 'reject' || decision === 'conflicting_sources') ? ' (required)' : ' (optional)'}
                      </span>
                      <textarea
                        aria-label="Reviewer notes"
                        rows={3}
                        placeholder={
                          decision === 'reject'
                            ? 'Explain why this proposal is rejected...'
                            : decision === 'conflicting_sources'
                              ? 'Document the unresolved conflict between sources...'
                              : 'Optional verification notes...'
                        }
                        value={notes}
                        onChange={e => setNotes(e.target.value)}
                        className="w-full rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 py-2 text-sm"
                      />
                    </label>

                    {formError && <div className="error-banner" role="alert">{formError}</div>}
                    {submitSuccess && (
                      <div className="notice success mt-3" role="status">
                        <CheckCircle2 size={16} className="shrink-0 mt-0.5" />
                        <span>{submitSuccess}</span>
                      </div>
                    )}

                    <div className="mt-4 flex flex-wrap gap-2">
                      <button
                        type="button"
                        className="primary-button"
                        onClick={handleOpenConfirm}
                        disabled={submitting}
                      >
                        Review &amp; confirm decision
                      </button>
                    </div>
                  </section>
                </div>
              )}
            </div>
          )}
        </>
      )}

      {activeTab === 'candidates' && (
        <section className="card mt-4">
          <div className="notice warning" role="note">
            <ShieldAlert size={18} className="shrink-0 mt-0.5" />
            <div>
              <strong>Read-only candidate overview</strong>
              <p className="text-xs mt-0.5">
                These missing-player candidates are strictly separated from existing-player metadata review. Candidate approval and insertion are disabled in Phase 2.4.1.
              </p>
            </div>
          </div>
          {candidatesError && <div className="error-banner" role="alert">{candidatesError}</div>}
          {!candidatesData ? (
            <div className="empty-state"><div className="loader" /><p>Loading candidates...</p></div>
          ) : (
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-[var(--border)] text-[var(--muted)]">
                    <th className="py-2 pr-3">Candidate</th>
                    <th className="py-2 pr-3">Gender</th>
                    <th className="py-2 pr-3">Level</th>
                    <th className="py-2 pr-3">Career span</th>
                    <th className="py-2 pr-3">Approval status</th>
                    <th className="py-2">Unresolved questions</th>
                  </tr>
                </thead>
                <tbody>
                  {candidatesData.items.map(cand => (
                    <tr key={cand.candidate_key} className="border-b border-[var(--border)]">
                      <td className="py-2 pr-3 font-semibold">{cand.display_name || cand.proposed_full_name}</td>
                      <td className="py-2 pr-3">{formatLabel(cand.gender_category)}</td>
                      <td className="py-2 pr-3">{formatLabel(cand.level)}</td>
                      <td className="py-2 pr-3">{formatValue(cand.career_span)}</td>
                      <td className="py-2 pr-3"><span className="pill">{formatLabel(cand.approval_status)}</span></td>
                      <td className="py-2 text-[var(--muted)]">{(cand.unresolved_questions ?? []).join('; ') || 'None noted'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {confirmOpen && selectedProposal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="confirm-metadata-title"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
        >
          <div className="card max-w-lg w-full space-y-3">
            <div className="flex items-start justify-between gap-2">
              <h2 id="confirm-metadata-title" className="text-lg font-semibold">Confirm review decision</h2>
              <button type="button" className="icon-button" aria-label="Cancel confirmation" onClick={() => setConfirmOpen(false)}>
                <X size={18} />
              </button>
            </div>
            <div className="space-y-1 text-xs">
              <div><strong>Player:</strong> {selectedProposal.display_name} (<code>{selectedProposal.player_id}</code>)</div>
              <div><strong>Decision:</strong> {DECISION_LABELS[decision]}</div>
              <div><strong>Reviewer:</strong> {reviewer.trim()}</div>
              <div><strong>Expected record version:</strong> v{selectedProposal.current_record?.record_version ?? '?'}</div>
              <div><strong>Fields to modify ({fieldsToModify.length}):</strong> {fieldsToModify.length ? fieldsToModify.join(', ') : 'None'}</div>
              <div><strong>Fields unchanged ({fieldsUnchanged.length}):</strong> {fieldsUnchanged.length ? fieldsUnchanged.join(', ') : 'None'}</div>
              <div><strong>Reviewer notes:</strong> {notes.trim() || 'None'}</div>
            </div>
            {!hasDirectUrl && fieldsToModify.length > 0 && (
              <div className="notice warning text-xs" role="note">
                <AlertTriangle size={16} className="shrink-0 mt-0.5" />
                <span>Source URL missing — independent source verification required for the selected fields.</span>
              </div>
            )}
            <div className="flex justify-end gap-2 pt-2">
              <button type="button" className="secondary-button" onClick={() => setConfirmOpen(false)} disabled={submitting}>
                Cancel
              </button>
              <button type="button" className="primary-button" onClick={handleSubmitDecision} disabled={submitting}>
                {submitting ? 'Submitting...' : 'Confirm & submit'}
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  )
}
