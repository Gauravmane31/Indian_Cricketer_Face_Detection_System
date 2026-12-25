import { describe, expect, it, vi } from 'vitest'
import { buildBatchCsv, downloadBatchCsv } from './batchCsv'

describe('batch CSV export', () => {
  it('exports every face, escapes filenames, and keeps per-image failures', () => {
    const csv = buildBatchCsv([
      {
        filename: 'match, "final".jpg',
        status: 'completed',
        prediction: {
          detected_faces: 2,
          faces: [
            { predicted_player: 'Virat Kohli', rejected: false, decision_score: 0.8 },
            { predicted_player: 'Unknown Player', rejected: true, decision_score: 0.3 },
          ],
          timings_ms: { total_ms: 125 },
        },
        error: null,
      },
      { filename: 'blank.jpg', status: 'error', prediction: null, error: 'No face was detected.' },
    ])
    expect(csv).toContain('"match, ""final"".jpg","completed","2","1","Virat Kohli","accepted","false","0.8","","125",""')
    expect(csv).toContain('"match, ""final"".jpg","completed","2","2","Unknown Player","unknown","true","0.3","","125",""')
    expect(csv).toContain('"blank.jpg","error","0","","","","","","","","No face was detected."')
  })

  it('neutralizes spreadsheet formula injection in filenames', () => {
    const csv = buildBatchCsv([
      {
        filename: '=CMD|calc.exe!A0.jpg',
        status: 'error',
        prediction: null,
        error: 'Unsupported',
      },
    ])
    expect(csv).toContain('"\'=CMD|calc.exe!A0.jpg"')
  })

  it('starts a named browser download and releases its object URL asynchronously', () => {
    const createUrl = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:results')
    const revokeUrl = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {})
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    vi.spyOn(window, 'setTimeout').mockImplementation(() => {
      expect(revokeUrl).not.toHaveBeenCalled()
      return 1
    })
    downloadBatchCsv([])
    expect(createUrl).toHaveBeenCalledOnce()
    expect(click).toHaveBeenCalledOnce()
    expect(revokeUrl).not.toHaveBeenCalled()
  })
})
