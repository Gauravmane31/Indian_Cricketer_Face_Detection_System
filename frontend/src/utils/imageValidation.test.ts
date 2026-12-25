import { describe, expect, it } from 'vitest'
import { validateImageFile } from './imageValidation'

describe('image upload validation', () => {
  it('accepts supported image MIME types and rejects wrong types and oversized files', () => {
    expect(validateImageFile(new File(['image'], 'face.jpg', { type: 'image/jpeg' }))).toBeNull()
    expect(validateImageFile(new File(['image'], 'face.png', { type: 'image/png' }))).toBeNull()
    expect(validateImageFile(new File(['text'], 'readme.txt', { type: 'text/plain' }))).toContain('Only JPG')
    const oversized = new File([new Uint8Array(10 * 1024 * 1024 + 1)], 'large.jpg', { type: 'image/jpeg' })
    expect(validateImageFile(oversized)).toContain('10 MB')
  })
})
