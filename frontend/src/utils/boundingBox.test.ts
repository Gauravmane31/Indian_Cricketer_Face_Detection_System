import { describe, expect, it } from 'vitest'
import { getContainedImageFit, scaleBoundingBox } from './boundingBox'

describe('contained image bounding-box scaling', () => {
  it('accounts for horizontal letterboxing in a portrait source', () => {
    const fit = getContainedImageFit(400, 800, 600, 420)
    const box = scaleBoundingBox({ x: 100, y: 200, width: 100, height: 200 }, fit)
    expect(fit.scale).toBeCloseTo(0.525)
    expect(fit.offsetX).toBeCloseTo(195)
    expect(box.left).toBeCloseTo(41.25)
    expect(box.top).toBeCloseTo(25)
    expect(box.width).toBeCloseTo(8.75)
    expect(box.height).toBeCloseTo(25)
  })

  it('returns a zero rectangle when dimensions are unavailable', () => {
    expect(scaleBoundingBox(
      { x: 1, y: 1, width: 2, height: 2 },
      getContainedImageFit(0, 0, 100, 100),
    )).toEqual({ left: 0, top: 0, width: 0, height: 0 })
  })
})
