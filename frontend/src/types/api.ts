export type DecisionState = 'accepted' | 'recognized' | 'uncertain' | 'unknown'

export type Health = {
  status: string
  model_ready: boolean
  model_state?: string
  recognition_backend?: string
  model_version?: string
  supported_identity_count?: number
  embedder_loaded?: boolean
  model_error: string | null
  model_load_seconds: number | null
}

export type ModelInfo = {
  recognition_backend?: string
  model_version?: string
  supported_identity_count?: number
  registry_player_count?: number
  prototype_index_present?: boolean
  supported_players: string[]
  model_architecture: string
  embedding_dimension: number
  classifier: string
  rejection: {
    threshold: number | null
    provisional: boolean | null
    backend: string | null
    method: string
    uncertain_margin_threshold?: number
    uncertain_score_band?: number
  }
  preprocessing: {
    face_detector: string
    crop: string
    input_size: number[]
    color_order: string
  }
  limitations: string[]
  model_ready: boolean
  model_state?: string
  embedder_loaded?: boolean
  load_seconds: number | null
}

export type FaceResult = {
  box: { x: number; y: number; width: number; height: number }
  player_id?: string | null
  predicted_class: string
  predicted_player: string
  gender_category?: string | null
  decision_state?: DecisionState
  rejected: boolean
  uncertain?: boolean
  uncertainty_reasons?: string[]
  decision_score: number
  score_margin?: number
  score_label?: string
  score_semantics: string
  alternatives: { player: string; score: number }[]
  quality: {
    face_width: number
    face_height: number
    face_area_fraction: number
    blur_laplacian_variance: number | null
    brightness_mean: number | null
    contrast_stddev: number | null
    warnings: string[]
  }
}

export type Prediction = {
  prediction_id: string
  recognition_backend?: string
  model_version?: string
  supported_identity_count?: number
  detected_faces: number
  faces: FaceResult[]
  processing_status: string
  error: string | null
  timings_ms: {
    image_decode_ms: number
    face_detection_ms: number
    embedding_extraction_ms: number | null
    classification_ms: number | null
    total_ms: number
  }
}

export type BatchItem = {
  filename: string
  status: string
  prediction: Prediction | null
  error: string | null
}

export type BatchResponse = {
  items: BatchItem[]
  count: number
  batch_timings_ms?: {
    embedding_extraction_ms: number | null
    classification_ms: number | null
    total_ms: number | null
  }
}
