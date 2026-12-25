import '@testing-library/jest-dom/vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const apiMocks = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  defaults: { baseURL: 'http://127.0.0.1:8002' },
}))

vi.mock('../services/api', () => ({ api: apiMocks }))

import MetadataReview from './MetadataReview'

const MOCK_RESPONSE = {
  schema_version: '1.0.0',
  summary: {},
  metrics: {
    total_proposals: 2,
    by_verification_status: { verified: 1, partially_verified: 0, conflicting_sources: 1, unverified: 0, insufficient_evidence: 0 },
    by_decision: { pending_human_approval: 2 },
    with_direct_source_url: 1,
    without_direct_source_url: 1,
    with_conflicts: 1,
    awaiting_human_review: 2,
  },
  total: 2,
  items: [
    {
      player_id: 'ind_w_harleen_deol',
      display_name: 'Harleen Deol',
      gender_category: 'women',
      priority_group: 'women_first_cohort_alternate',
      verification_status: 'conflicting_sources',
      decision: 'pending_human_approval',
      proposed_fields: {
        full_name: 'Harleen Kaur Deol',
        batting_style: 'right_hand_bat',
      },
      conflicts: ['Bowling style differs across sources (leg break vs off-break).'],
      sources: [
        {
          source_tier: 2,
          source_name: 'ESPNcricinfo',
          source_url: 'https://www.espncricinfo.com/cricketers/harleen-deol-1110037',
          retrieval_date: '2026-12-23',
          evidence_note: 'Confirms batter profile.',
        },
      ],
      has_direct_source_url: true,
      current_record: {
        player_id: 'ind_w_harleen_deol',
        full_name: 'Harleen Deol',
        display_name: 'Harleen Deol',
        aliases: [],
        gender_category: 'women',
        level: 'international',
        participation_categories: ['international'],
        career_status: 'unverified',
        career_span: { start_year: null, end_year: null, verified: false },
        playing_role: 'unverified',
        batting_style: 'unverified',
        bowling_style: 'unverified',
        teams: [],
        competitions: [],
        notes: '',
        metadata_status: 'unverified',
        metadata_verified: false,
        image_review_status: 'image_review_pending',
        dataset_eligibility_status: 'not_eligible',
        record_version: 1,
        metadata_sources: [],
      },
    },
    {
      player_id: 'ind_w_radha_yadav',
      display_name: 'Radha Yadav',
      gender_category: 'women',
      priority_group: 'women_first_cohort_alternate',
      verification_status: 'verified',
      decision: 'pending_human_approval',
      proposed_fields: {
        full_name: 'Radha Prakash Yadav',
        career_status: 'active',
      },
      conflicts: [],
      sources: [
        {
          source_tier: 1,
          source_name: 'BCCI Official',
          source_url: null,
          retrieval_date: '2026-12-23',
          evidence_note: 'No direct URL stored.',
        },
      ],
      has_direct_source_url: false,
      current_record: {
        player_id: 'ind_w_radha_yadav',
        full_name: 'Radha Yadav',
        display_name: 'Radha Yadav',
        aliases: [],
        gender_category: 'women',
        level: 'international',
        participation_categories: ['international'],
        career_status: 'unverified',
        career_span: { start_year: null, end_year: null, verified: false },
        playing_role: 'unverified',
        batting_style: 'unverified',
        bowling_style: 'unverified',
        teams: [],
        competitions: [],
        notes: '',
        metadata_status: 'unverified',
        metadata_verified: false,
        image_review_status: 'image_review_pending',
        dataset_eligibility_status: 'not_eligible',
        record_version: 1,
        metadata_sources: [],
      },
    },
  ],
}

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

beforeEach(() => {
  apiMocks.get.mockReset()
  apiMocks.post.mockReset()
  apiMocks.get.mockResolvedValue({ data: MOCK_RESPONSE })
})

describe('MetadataReview (Phase 2.4.1)', () => {
  it('renders backend metrics, conflict warning, field comparison, and no global approve-all button', async () => {
    render(<MetadataReview />)
    expect(await screen.findByText('Harleen Kaur Deol')).toBeInTheDocument()
    expect(screen.getByText(/Bowling style differs across sources/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /approve all proposals/i })).not.toBeInTheDocument()
    expect(screen.getByText('Total proposals')).toBeInTheDocument()
  })

  it('displays explicit missing source URL warning when source_url is null', async () => {
    render(<MetadataReview />)
    fireEvent.click(await screen.findByRole('button', { name: /Radha Yadav/ }))
    const warnings = await screen.findAllByText(/Source URL missing — independent source verification required\./)
    expect(warnings.length).toBeGreaterThanOrEqual(1)
  })

  it('forwards search and filter params to backend', async () => {
    render(<MetadataReview />)
    await screen.findByText('Harleen Kaur Deol')
    fireEvent.change(screen.getByLabelText('Search proposals by player name'), { target: { value: 'radha' } })
    fireEvent.change(screen.getByLabelText('Filter by source URL completeness'), { target: { value: 'no' } })
    await waitFor(() => {
      const lastCall = apiMocks.get.mock.calls.at(-1)
      expect(lastCall?.[1]?.params?.q).toBe('radha')
      expect(lastCall?.[1]?.params?.has_source_url).toBe('no')
    })
  })

  it('enforces reviewer identity, partial field selection (none pre-selected), and reject reason', async () => {
    render(<MetadataReview />)
    await screen.findByText('Harleen Kaur Deol')

    // Missing reviewer identity blocks confirmation dialog.
    fireEvent.click(screen.getByRole('button', { name: /Review & confirm decision/i }))
    expect(await screen.findByText(/Reviewer identity is required/)).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText('Reviewer identity'), { target: { value: 'gaurav' } })

    // approve_selected starts with 0 selected fields.
    fireEvent.change(screen.getByLabelText('Review decision'), { target: { value: 'approve_selected' } })
    const checkbox = screen.getByLabelText('Select field full_name') as HTMLInputElement
    expect(checkbox.checked).toBe(false)
    fireEvent.click(screen.getByRole('button', { name: /Review & confirm decision/i }))
    expect(await screen.findByText(/Select at least one field/)).toBeInTheDocument()

    // reject requires explicit reason.
    fireEvent.change(screen.getByLabelText('Review decision'), { target: { value: 'reject' } })
    fireEvent.click(screen.getByRole('button', { name: /Review & confirm decision/i }))
    expect(await screen.findByText(/An explicit rejection reason is required/)).toBeInTheDocument()
  })

  it('opens individual approve_all confirmation, submits to backend, and refreshes list', async () => {
    apiMocks.post.mockResolvedValue({ data: { record_version: 2, decision: 'approve_all' } })
    render(<MetadataReview />)
    await screen.findByText('Harleen Kaur Deol')

    fireEvent.change(screen.getByLabelText('Reviewer identity'), { target: { value: 'gaurav' } })
    fireEvent.change(screen.getByLabelText('Review decision'), { target: { value: 'approve_all' } })
    fireEvent.click(screen.getByRole('button', { name: /Review & confirm decision/i }))

    expect(await screen.findByRole('dialog')).toBeInTheDocument()
    const callsBefore = apiMocks.get.mock.calls.length
    fireEvent.click(screen.getByRole('button', { name: /Confirm & submit/i }))

    await waitFor(() => {
      expect(apiMocks.post).toHaveBeenCalledWith(
        '/api/registry/metadata-proposals/ind_w_harleen_deol/review',
        expect.objectContaining({
          decision: 'approve_all',
          reviewer: 'gaurav',
          expected_record_version: 1,
        }),
      )
      expect(apiMocks.get.mock.calls.length).toBeGreaterThan(callsBefore)
    })
    expect(await screen.findByText(/Saved "approve_all"/)).toBeInTheDocument()
  })

  it('handles unresolved decision and API failures without showing fake success', async () => {
    apiMocks.post.mockRejectedValue({
      isAxiosError: true,
      response: { data: { detail: 'Stale record_version conflict.' } },
    })
    render(<MetadataReview />)
    await screen.findByText('Harleen Kaur Deol')

    fireEvent.change(screen.getByLabelText('Reviewer identity'), { target: { value: 'gaurav' } })
    fireEvent.change(screen.getByLabelText('Review decision'), { target: { value: 'unresolved' } })
    fireEvent.change(screen.getByLabelText('Reviewer notes'), { target: { value: 'Need official link.' } })
    fireEvent.click(screen.getByRole('button', { name: /Review & confirm decision/i }))
    fireEvent.click(await screen.findByRole('button', { name: /Confirm & submit/i }))

    expect(await screen.findByText(/Stale record_version conflict\./)).toBeInTheDocument()
    expect(screen.queryByText(/Saved "/)).not.toBeInTheDocument()
  })

  it('shows read-only candidates tab cleanly separated from approval controls', async () => {
    apiMocks.get.mockImplementation((path: string) => {
      if (path === '/api/registry/candidates') {
        return Promise.resolve({
          data: {
            schema_version: '1.0.0',
            summary: {},
            total: 1,
            items: [
              {
                candidate_key: 'cand_m_arshdeep_singh',
                proposed_full_name: 'Arshdeep Singh',
                gender_category: 'men',
                level: 'international',
                participation_categories: ['international'],
                career_status: 'active',
                career_span: { start_year: 2022, end_year: null, verified: true },
                playing_role: 'bowler',
                inclusion_evidence: 'T20I 2022',
                approval_status: 'pending_human_approval',
                unresolved_questions: ['Confirm IPL team'],
                sources: [],
              },
            ],
          },
        })
      }
      return Promise.resolve({ data: MOCK_RESPONSE })
    })

    render(<MetadataReview />)
    fireEvent.click(await screen.findByRole('tab', { name: /New-player candidates/i }))
    expect(await screen.findByText('Arshdeep Singh')).toBeInTheDocument()
    expect(screen.getByText(/Candidate approval and insertion are disabled in Phase 2.4.1/)).toBeInTheDocument()
  })
})
