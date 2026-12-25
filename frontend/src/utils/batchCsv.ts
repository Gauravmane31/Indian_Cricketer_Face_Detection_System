type CsvFace = {
  predicted_player: string
  decision_state?: string
  rejected: boolean
  uncertain?: boolean
  decision_score: number
  score_margin?: number
}

type CsvPrediction = {
  detected_faces: number
  faces: CsvFace[]
  timings_ms: { total_ms: number }
}

export type CsvBatchItem = {
  filename: string
  status: string
  prediction: CsvPrediction | null
  error: string | null
}

export function buildBatchCsv(items: CsvBatchItem[]): string {
  const rows: string[][] = [[
    'filename',
    'status',
    'detected_faces',
    'face_index',
    'prediction',
    'decision_state',
    'unknown_rejected',
    'decision_score',
    'score_margin',
    'duration_ms',
    'error',
  ]]
  for (const item of items) {
    const prediction = item.prediction
    const faces = prediction?.faces ?? []
    if (!prediction || faces.length === 0) {
      rows.push([
        item.filename,
        item.status,
        String(prediction?.detected_faces ?? 0),
        '',
        '',
        '',
        '',
        '',
        '',
        String(prediction?.timings_ms.total_ms ?? ''),
        item.error ?? '',
      ])
      continue
    }
    faces.forEach((face, index) => {
      const state = face.decision_state ?? (face.rejected ? 'unknown' : (face.uncertain ? 'uncertain' : 'accepted'))
      rows.push([
        item.filename,
        item.status,
        String(prediction.detected_faces),
        String(index + 1),
        face.predicted_player,
        state,
        String(face.rejected),
        String(face.decision_score),
        face.score_margin !== undefined ? String(face.score_margin) : '',
        String(prediction.timings_ms.total_ms),
        '',
      ])
    })
  }
  return rows.map(row => row.map(escapeCsv).join(',')).join('\r\n')
}

export function downloadBatchCsv(items: CsvBatchItem[]): void {
  const blob = new Blob([buildBatchCsv(items)], { type: 'text/csv;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = 'cricket-id-results.csv'
  document.body.append(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 0)
}

function escapeCsv(value: string): string {
  // Neutralize spreadsheet formula injection (=, +, -, @, tab, CR).
  const safe = /^[=+\-@\t\r]/.test(value) ? `'${value}` : value
  return `"${safe.replaceAll('"', '""')}"`
}
