import '@testing-library/jest-dom/vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const apiMocks = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  defaults: { baseURL: 'http://127.0.0.1:8002' },
}))

vi.mock('../services/api', () => ({ api: apiMocks }))

import Players from './Players'
import DatasetManager from './DatasetManager'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

beforeEach(() => {
  apiMocks.get.mockReset()
  apiMocks.post.mockReset()
})

describe('Player Explorer', () => {
  it('renders registry counts, players, and detail panel', async () => {
    apiMocks.get.mockResolvedValue({
      data: {
        total: 1,
        limit: 24,
        offset: 0,
        registry_summary: {
          total_registered: 329,
          by_gender: {
            men: { registered: 247, with_images: 245, included_in_v1_model: 5, raw_images: 6107 },
            women: { registered: 82, with_images: 79, included_in_v1_model: 0, raw_images: 1580 },
          },
        },
        items: [
          {
            player_id: 'ind_w_smriti_mandhana',
            full_name: 'Smriti Mandhana',
            display_name: 'Smriti Mandhana',
            aliases: [],
            gender_category: 'women',
            level: 'international',
            career_status: 'active',
            playing_role: 'batter',
            batting_style: 'left_hand_bat',
            bowling_style: 'right_arm_medium',
            teams: ['India Women'],
            competitions: ['ODI', 'WPL'],
            source_folder: 'Smriti Mandhana',
            source_dataset: 'kaggle',
            license_status: 'cc0_declared_unverified_third_party_rights',
            raw_image_count: 20,
            valid_face_crop_count: 0,
            unique_image_count: 20,
            review_status: 'Pending',
            model_inclusion_status: 'registered_not_trained',
            metadata_verified: true,
            notes: '',
          },
        ],
      },
    })
    render(<Players />)
    expect(await screen.findByText('Smriti Mandhana')).toBeInTheDocument()
    fireEvent.click(screen.getByText('Smriti Mandhana'))
    expect(await screen.findByText(/Player details · ind_w_smriti_mandhana/)).toBeInTheDocument()
  })
})

describe('Dataset Manager (Phase 2)', () => {
  beforeEach(() => {
    apiMocks.get.mockImplementation((path: string) => {
      if (path === '/api/dataset/summary') {
        return Promise.resolve({
          data: {
            total_folders_scanned: 324,
            total_images_scanned: 7687,
            overall_integrity_counts: { valid: 7633, corrupt: 13, duplicate: 24, unsupported_format: 17 },
            exact_duplicate_groups: 22,
            exact_duplicate_extra_files: 24,
            cross_identity_duplicate_groups: 19,
            by_gender: {
              men: { total_images: 6107, unique_valid_images: 6067 },
              women: { total_images: 1580, unique_valid_images: 1566 },
            },
            license_notice: 'CC0 declared; third-party rights unverified.',
          },
        })
      }
      if (path === '/api/dataset/duplicates') {
        return Promise.resolve({
          data: {
            summary: {
              total_groups: 22,
              cross_identity_groups: 19,
              cross_gender_groups: 2,
              intra_identity_groups: 3,
              resolved_groups: 0,
              unresolved_groups: 22,
              unresolved_cross_identity_groups: 19,
              blocked_player_ids: ['ind_m_rashid_patel', 'ind_w_yastika_bhatia'],
            },
            total: 1,
            groups: [{
              group_id: 'dup_6e5598dcd0c1',
              sha256_prefix: '6e5598dcd0c1',
              cross_identity: true,
              cross_gender: true,
              player_ids: ['ind_m_rashid_patel', 'ind_w_yastika_bhatia'],
              genders: ['men', 'women'],
              file_count: 2,
              resolution_status: 'unresolved',
              resolved: false,
              blocks_training: true,
              images: [
                { item_id: 'Rashid Patel/Image_6.jpg', player_id: 'ind_m_rashid_patel', display_name: 'Rashid Patel', gender_category: 'men', source_folder: 'Rashid Patel', width: 500, height: 500, integrity_status: 'valid', source_dataset: 'kaggle', license_status: 'unverified', attribution_note: '' },
                { item_id: 'Yastika Bhatia/Image_15.jpg', player_id: 'ind_w_yastika_bhatia', display_name: 'Yastika Bhatia', gender_category: 'women', source_folder: 'Yastika Bhatia', width: 500, height: 500, integrity_status: 'duplicate', source_dataset: 'kaggle', license_status: 'unverified', attribution_note: '' },
              ],
            }],
          },
        })
      }
      if (path === '/api/dataset/cohort') {
        return Promise.resolve({
          data: {
            min_approved_images: 10,
            cohort_note: 'Men 15, Women 8 verified clean.',
            overall: { selected_players: 23, ready_for_training: 0, duplicate_conflicts: 0, total_images: 535, approved_images: 0, pending_images: 535 },
            by_gender: {
              men: { selected_players: 15, ready_for_training: 0, duplicate_conflicts: 0, total_images: 375, valid_unique_images: 375, approved_images: 0, pending_images: 375 },
              women: { selected_players: 8, ready_for_training: 0, duplicate_conflicts: 0, total_images: 160, valid_unique_images: 159, approved_images: 0, pending_images: 160 },
            },
            men_cohort: [{ player_id: 'ind_m_virat_kohli', display_name: 'Virat Kohli', gender_category: 'men', career_status: 'active', total_images: 25, valid_unique_images: 25, approved_images: 0, pending_images: 25, rejected_images: 0, uncertain_images: 0, duplicate_conflict: false, integrity_issues: [], readiness_status: 'pending_human_review', eligible_for_training: false }],
            women_cohort: [{ player_id: 'ind_w_smriti_mandhana', display_name: 'Smriti Mandhana', gender_category: 'women', career_status: 'active', total_images: 20, valid_unique_images: 20, approved_images: 0, pending_images: 20, rejected_images: 0, uncertain_images: 0, duplicate_conflict: false, integrity_issues: [], readiness_status: 'pending_human_review', eligible_for_training: false }],
            affected_selected_cohort_duplicates: [],
          },
        })
      }
      if (path === '/api/dataset/readiness') {
        return Promise.resolve({
          data: {
            min_approved_images: 10,
            overall: { total_players: 329, total_images: 7687, approved_images: 0, pending_images: 7687, rejected_images: 0, uncertain_images: 0, readiness_counts: {} },
            by_gender: {
              men: { registered_players: 247, players_with_images: 245, approved_images: 0, pending_images: 6107, rejected_images: 0, ready_for_training: 0, duplicate_conflicts: 16, insufficient_approved_images: 1, pending_human_review: 228, missing_authorized_images: 2 },
              women: { registered_players: 82, players_with_images: 79, approved_images: 0, pending_images: 1580, rejected_images: 0, ready_for_training: 0, duplicate_conflicts: 14, insufficient_approved_images: 0, pending_human_review: 65, missing_authorized_images: 3 },
            },
          },
        })
      }
      return Promise.resolve({
        data: {
          total: 2,
          decisions_recorded: 0,
          progress_counts: { Pending: 7687, Approved: 0, Rejected: 0, Uncertain: 0 },
          items: [
            { item_id: 'Smriti Mandhana/Image_1.jpg', player_id: 'ind_w_smriti_mandhana', display_name: 'Smriti Mandhana', gender_category: 'women', integrity_status: 'valid', width: 600, height: 600, extension: '.jpg', license_status: 'unverified', review_status: 'Pending', reviewer: '', reviewed_at_utc: '' },
            { item_id: 'Virat Kohli/Image_1.jpg', player_id: 'ind_m_virat_kohli', display_name: 'Virat Kohli', gender_category: 'men', integrity_status: 'valid', width: 600, height: 600, extension: '.jpg', license_status: 'unverified', review_status: 'Pending', reviewer: '', reviewed_at_utc: '' },
          ],
        },
      })
    })
  })

  it('supports single approve, blocks mixed-player batch review, and resolves duplicates', async () => {
    apiMocks.post.mockResolvedValue({ data: { decision: 'Approved' } })
    render(<DatasetManager />)
    expect(await screen.findByText('324')).toBeInTheDocument()

    // Single approve
    fireEvent.click(screen.getByRole('button', { name: 'Approve Smriti Mandhana/Image_1.jpg' }))
    await waitFor(() => expect(apiMocks.post).toHaveBeenCalledWith('/api/dataset/review', expect.objectContaining({ decision: 'Approved' })))

    // Mixed player batch selection is blocked
    fireEvent.click(screen.getByLabelText('Select Smriti Mandhana/Image_1.jpg'))
    fireEvent.click(screen.getByLabelText('Select Virat Kohli/Image_1.jpg'))
    expect(await screen.findByText(/Mixed players selected/)).toBeInTheDocument()

    // Duplicate groups tab
    fireEvent.click(screen.getByRole('button', { name: /Duplicate Groups/ }))
    expect(await screen.findByText('dup_6e5598dcd0c1')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Exclude' }))
    await waitFor(() => expect(apiMocks.post).toHaveBeenCalledWith('/api/dataset/duplicates/resolve', expect.objectContaining({ decision: 'exclude' })))

    // Training readiness tab
    fireEvent.click(screen.getByRole('button', { name: 'Training Readiness' }))
    expect(await screen.findByText(/Minimum approved images required: 10/)).toBeInTheDocument()
  })
})
