import '@testing-library/jest-dom/vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const apiMocks = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  defaults: { baseURL: 'http://127.0.0.1:8002' },
}))

vi.mock('./services/api', () => ({ api: apiMocks }))

import App from './App'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

beforeEach(() => {
  localStorage.clear()
  document.documentElement.classList.remove('dark')
  apiMocks.get.mockImplementation((path: string) => {
    if (path === '/api/health') {
      return Promise.resolve({ data: { status: 'ok', model_ready: true, model_error: null, model_load_seconds: 0.1 } })
    }
    return Promise.resolve({
      data: {
        supported_players: ['Virat Kohli'],
        model_architecture: 'FaceNet + SVM',
        embedding_dimension: 512,
        classifier: 'linear SVM',
        rejection: { threshold: 0.49, provisional: false, backend: 'facenet_svm', method: 'calibrated' },
        preprocessing: { face_detector: 'Haar', crop: 'face crop', input_size: [224, 224], color_order: 'RGB' },
        limitations: [],
        model_ready: true,
        load_seconds: 0.1,
      },
    })
  })
  apiMocks.post.mockReset()
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    disconnect() {}
  })
  vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:test-image')
  vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {})
})

describe('application shell', () => {
  it('renders navigation and dashboard data from the backend', async () => {
    render(<App />)
    expect(screen.getByText('Face identification workspace')).toBeInTheDocument()
    expect(screen.getByText('Face Identification')).toBeInTheDocument()
    expect(screen.getByText('Batch Analysis')).toBeInTheDocument()
    await screen.findByText('512D')
  })

  it('persists theme preference after remount', async () => {
    const first = render(<App />)
    fireEvent.click(screen.getByRole('button', { name: 'Toggle theme' }))
    await waitFor(() => expect(document.documentElement).toHaveClass('dark'))
    expect(localStorage.getItem('theme')).toBe('dark')
    first.unmount()
    render(<App />)
    expect(document.documentElement).toHaveClass('dark')
  })

  it('shows API errors instead of fabricating a result', async () => {
    apiMocks.post.mockRejectedValueOnce({
      isAxiosError: true,
      response: { data: { detail: 'No face was detected.' } },
    })
    render(<App />)
    fireEvent.click(screen.getByRole('link', { name: /Face Identification/ }))
    const input = screen.getByLabelText(/Drop an image here/)
    fireEvent.change(input, {
      target: { files: [new File(['image'], 'portrait.jpg', { type: 'image/jpeg' })] },
    })
    fireEvent.click(screen.getByRole('button', { name: /Analyze image/ }))
    expect(await screen.findByText('No face was detected.')).toBeInTheDocument()
    expect(apiMocks.post).toHaveBeenCalledTimes(1)
  })

  it('shows the configured backend address when a prediction request gets no response', async () => {
    apiMocks.post.mockRejectedValueOnce({
      isAxiosError: true,
      message: 'Network Error',
      response: undefined,
    })
    render(<App />)
    fireEvent.click(screen.getByRole('link', { name: /Face Identification/ }))
    fireEvent.change(screen.getByLabelText(/Drop an image here/), {
      target: { files: [new File(['image'], 'portrait.jpg', { type: 'image/jpeg' })] },
    })
    fireEvent.click(screen.getByRole('button', { name: /Analyze image/ }))
    expect(await screen.findByText(/No response from backend at http:\/\/127\.0\.0\.1:8002/)).toBeInTheDocument()
  })

  it('shows the backend-unavailable state when health requests fail', async () => {
    apiMocks.get.mockRejectedValue(new Error('connection refused'))
    render(<App />)
    expect(await screen.findAllByText('Backend unavailable')).not.toHaveLength(0)
  })

  it('distinguishes a connected backend from an unready model', async () => {
    apiMocks.get.mockImplementation((path: string) => {
      if (path === '/api/health') {
        return Promise.resolve({ data: { status: 'ok', model_ready: false, model_error: 'Missing model', model_load_seconds: null } })
      }
      return Promise.resolve({ data: { supported_players: [], model_ready: false } })
    })
    render(<App />)
    expect(await screen.findByText('Backend connected')).toBeInTheDocument()
    expect(screen.getByText('Model not ready')).toBeInTheDocument()
  })

  it('rejects unsupported image types before requesting the API', async () => {
    render(<App />)
    fireEvent.click(screen.getByRole('link', { name: /Face Identification/ }))
    fireEvent.change(screen.getByLabelText(/Drop an image here/), {
      target: { files: [new File(['text'], 'notes.txt', { type: 'text/plain' })] },
    })
    expect(await screen.findByText('Only JPG, JPEG, and PNG files are supported.')).toBeInTheDocument()
    expect(apiMocks.post).not.toHaveBeenCalled()
  })

  it('continues a mixed batch and shows skipped invalid files', async () => {
    apiMocks.post.mockResolvedValueOnce({
      data: {
        items: [{
          filename: 'portrait.jpg',
          status: 'completed',
          error: null,
          prediction: {
            detected_faces: 1,
            faces: [{ predicted_player: 'Virat Kohli', rejected: false, decision_score: 0.8 }],
            timings_ms: { total_ms: 125 },
          },
        }],
        count: 1,
      },
    })
    render(<App />)
    fireEvent.click(screen.getByRole('link', { name: /Batch Analysis/ }))
    const input = document.querySelector('input[type="file"]') as HTMLInputElement
    fireEvent.change(input, {
      target: {
        files: [
          new File(['image'], 'portrait.jpg', { type: 'image/jpeg' }),
          new File(['text'], 'notes.txt', { type: 'text/plain' }),
        ],
      },
    })
    expect(await screen.findByText(/1 invalid file/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Run batch' }))
    expect(await screen.findByText('Virat Kohli')).toBeInTheDocument()
    expect(screen.getByText('notes.txt')).toBeInTheDocument()
    expect(apiMocks.post).toHaveBeenCalledTimes(1)
    const form = apiMocks.post.mock.calls[0][1] as FormData
    expect(form.getAll('files')).toHaveLength(1)
  })

  it('accepts a supported image dropped onto the upload area', async () => {
    render(<App />)
    fireEvent.click(screen.getByRole('link', { name: /Face Identification/ }))
    const dropzone = screen.getByText('Drop an image here').closest('label')
    expect(dropzone).not.toBeNull()
    fireEvent.drop(dropzone as HTMLLabelElement, {
      dataTransfer: {
        files: [new File(['image'], 'dropped.jpg', { type: 'image/jpeg' })],
      },
    })
    expect(await screen.findByRole('img', { name: 'Selected preview' })).toBeInTheDocument()
    expect(screen.getByText('dropped.jpg')).toBeInTheDocument()
  })

  it('renders accepted, uncertain, and unknown multi-face predictions honestly', async () => {
    apiMocks.post.mockResolvedValueOnce({
      data: {
        prediction_id: 'pred-1',
        detected_faces: 3,
        processing_status: 'completed',
        error: null,
        timings_ms: {
          image_decode_ms: 1,
          face_detection_ms: 10,
          embedding_extraction_ms: 110,
          classification_ms: 0.7,
          total_ms: 121.7,
        },
        faces: [
          {
            box: { x: 10, y: 10, width: 40, height: 40 },
            predicted_class: 'virat_kohli',
            predicted_player: 'Virat Kohli',
            decision_state: 'accepted',
            rejected: false,
            uncertain: false,
            uncertainty_reasons: [],
            decision_score: 0.84,
            score_margin: 0.72,
            score_semantics: 'Uncalibrated SVM score',
            alternatives: [{ player: 'Rohit Sharma', score: 0.12 }],
            quality: { face_width: 40, face_height: 40, face_area_fraction: 0.1, blur_laplacian_variance: 80, brightness_mean: 120, contrast_stddev: 40, warnings: [] },
          },
          {
            box: { x: 60, y: 10, width: 40, height: 40 },
            predicted_class: 'rohit_sharma',
            predicted_player: 'Rohit Sharma',
            decision_state: 'uncertain',
            rejected: false,
            uncertain: true,
            uncertainty_reasons: ['Narrow margin between top two candidate classes.'],
            decision_score: 0.54,
            score_margin: 0.08,
            score_semantics: 'Uncalibrated SVM score',
            alternatives: [{ player: 'Hardik Pandya', score: 0.46 }],
            quality: { face_width: 40, face_height: 40, face_area_fraction: 0.1, blur_laplacian_variance: 80, brightness_mean: 120, contrast_stddev: 40, warnings: [] },
          },
          {
            box: { x: 110, y: 10, width: 40, height: 40 },
            predicted_class: 'unknown',
            predicted_player: 'Unknown Player',
            decision_state: 'unknown',
            rejected: true,
            uncertain: false,
            uncertainty_reasons: [],
            decision_score: 0.31,
            score_margin: 0.05,
            score_semantics: 'Uncalibrated SVM score',
            alternatives: [],
            quality: { face_width: 40, face_height: 40, face_area_fraction: 0.1, blur_laplacian_variance: 80, brightness_mean: 120, contrast_stddev: 40, warnings: [] },
          },
        ],
      },
    })
    render(<App />)
    fireEvent.click(screen.getByRole('link', { name: /Face Identification/ }))
    fireEvent.change(screen.getByLabelText(/Drop an image here/), {
      target: { files: [new File(['image'], 'group.jpg', { type: 'image/jpeg' })] },
    })
    fireEvent.click(screen.getByRole('button', { name: /Analyze image/ }))
    expect(await screen.findByText('3 faces')).toBeInTheDocument()
    expect(screen.getByText('Accepted')).toBeInTheDocument()
    expect(screen.getByText('Uncertain')).toBeInTheDocument()
    expect(screen.getByText('Rejected')).toBeInTheDocument()
    expect(screen.getByText(/Narrow margin between top two candidate classes/)).toBeInTheDocument()
    expect(screen.getAllByText('Uncalibrated SVM score')).toHaveLength(6)
  })

  it('displays Prototype Cosine backend, version, and score label without SVM wording', async () => {
    apiMocks.post.mockResolvedValueOnce({
      data: {
        prediction_id: 'pred-proto-1',
        recognition_backend: 'prototype_cosine',
        model_version: 'v2.0.0-prototype-cosine',
        supported_identity_count: 2,
        detected_faces: 1,
        processing_status: 'completed',
        error: null,
        timings_ms: {
          image_decode_ms: 1,
          face_detection_ms: 5,
          embedding_extraction_ms: 100,
          classification_ms: 0.1,
          total_ms: 106.1,
        },
        faces: [{
          box: { x: 10, y: 10, width: 40, height: 40 },
          player_id: 'ind_w_smriti_mandhana',
          predicted_class: 'ind_w_smriti_mandhana',
          predicted_player: 'Smriti Mandhana',
          gender_category: 'women',
          decision_state: 'recognized',
          rejected: false,
          uncertain: false,
          uncertainty_reasons: [],
          decision_score: 0.88,
          score_margin: 0.34,
          score_label: 'Cosine similarity (uncalibrated)',
          score_semantics: 'Cosine similarity in [-1, 1] to L2-normalized identity centroids; not a calibrated probability.',
          alternatives: [],
          quality: { face_width: 40, face_height: 40, face_area_fraction: 0.1, blur_laplacian_variance: 80, brightness_mean: 120, contrast_stddev: 40, warnings: [] },
        }],
      },
    })
    render(<App />)
    fireEvent.click(screen.getByRole('link', { name: /Face Identification/ }))
    fireEvent.change(screen.getByLabelText(/Drop an image here/), {
      target: { files: [new File(['image'], 'smriti.jpg', { type: 'image/jpeg' })] },
    })
    fireEvent.click(screen.getByRole('button', { name: /Analyze image/ }))
    expect(await screen.findAllByText('Smriti Mandhana')).toHaveLength(2)
    expect(screen.getByText('Recognized')).toBeInTheDocument()
    expect(screen.getByText('v2.0.0-prototype-cosine')).toBeInTheDocument()
    expect(screen.getByText('Cosine similarity (uncalibrated)')).toBeInTheDocument()
    expect(screen.queryByText(/Uncalibrated SVM score/)).not.toBeInTheDocument()
  })
})
