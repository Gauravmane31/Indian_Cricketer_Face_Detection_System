export type ResearchStatus =
  | 'verified'
  | 'partially_verified'
  | 'unverified'
  | 'conflicting_sources'
  | 'insufficient_evidence'

export type ReviewDecision =
  | 'approve_all'
  | 'approve_selected'
  | 'partially_verified'
  | 'conflicting_sources'
  | 'reject'
  | 'unresolved'

export type ProposalSource = {
  source_tier: 1 | 2 | 3
  source_name: string
  source_url: string | null
  retrieval_date: string
  evidence_note?: string
}

export type CurrentRegistrySnapshot = {
  player_id: string
  full_name: string
  display_name: string
  aliases: string[]
  gender_category: 'men' | 'women' | 'unspecified'
  level: string
  participation_categories: string[]
  career_status: string
  career_span: { start_year: number | null; end_year: number | null; verified: boolean }
  playing_role: string
  batting_style: string
  bowling_style: string
  teams: string[]
  competitions: string[]
  notes: string
  metadata_status: string
  metadata_verified: boolean
  image_review_status: string
  dataset_eligibility_status: string
  record_version: number
  metadata_sources: ProposalSource[]
}

export type MetadataProposal = {
  player_id: string
  display_name: string
  gender_category: 'men' | 'women'
  priority_group?: string
  verification_status: ResearchStatus
  decision: string
  proposed_fields: Record<string, unknown>
  conflicts: string[]
  sources: ProposalSource[]
  has_direct_source_url?: boolean
  current_record?: CurrentRegistrySnapshot | null
  reviewed_by?: string
  reviewed_at_utc?: string
  reviewer_notes?: string
  approved_fields?: string[]
  unresolved_fields?: string[]
}

export type ProposalMetrics = {
  total_proposals: number
  by_verification_status: Record<string, number>
  by_decision: Record<string, number>
  with_direct_source_url: number
  without_direct_source_url: number
  with_conflicts: number
  awaiting_human_review: number
}

export type MetadataProposalsResponse = {
  schema_version: string
  summary: Record<string, unknown>
  metrics: ProposalMetrics
  total: number
  items: MetadataProposal[]
}

export type NewPlayerCandidate = {
  candidate_key: string
  proposed_full_name: string
  display_name?: string
  gender_category: 'men' | 'women'
  level: string
  participation_categories: string[]
  career_status: string
  career_span: { start_year: number | null; end_year: number | null; verified: boolean }
  playing_role: string
  inclusion_evidence: string
  approval_status: string
  unresolved_questions?: string[]
  sources: ProposalSource[]
}

export type CandidatesResponse = {
  schema_version: string
  summary: Record<string, unknown>
  total: number
  items: NewPlayerCandidate[]
}
