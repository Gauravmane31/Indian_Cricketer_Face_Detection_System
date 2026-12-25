const MAX_IMAGE_BYTES = 10 * 1024 * 1024
const SUPPORTED_IMAGE_TYPES = new Set(['image/jpeg', 'image/png'])
const SUPPORTED_EXTENSIONS = new Set(['jpg', 'jpeg', 'png'])

export function validateImageFile(file: File): string | null {
  const ext = file.name.includes('.')
    ? file.name.split('.').pop()?.toLowerCase() ?? ''
    : ''
  const mimeValid = file.type ? SUPPORTED_IMAGE_TYPES.has(file.type) : false
  const extValid = SUPPORTED_EXTENSIONS.has(ext)
  if (!mimeValid && !(file.type === '' && extValid)) {
    return 'Only JPG, JPEG, and PNG files are supported.'
  }
  if (file.type && !extValid && !SUPPORTED_IMAGE_TYPES.has(file.type)) {
    return 'Only JPG, JPEG, and PNG files are supported.'
  }
  if (file.size === 0) {
    return 'Uploaded file is empty.'
  }
  if (file.size > MAX_IMAGE_BYTES) {
    return 'File exceeds the 10 MB limit.'
  }
  return null
}
