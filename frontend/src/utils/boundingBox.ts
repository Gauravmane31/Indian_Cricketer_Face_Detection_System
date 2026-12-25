export type BoundingBox = { x: number; y: number; width: number; height: number }
export type ImageFit = {
  scale: number
  offsetX: number
  offsetY: number
  containerWidth: number
  containerHeight: number
}

export function getContainedImageFit(
  naturalWidth: number,
  naturalHeight: number,
  containerWidth: number,
  containerHeight: number,
): ImageFit {
  if (
    naturalWidth <= 0 ||
    naturalHeight <= 0 ||
    containerWidth <= 0 ||
    containerHeight <= 0
  ) {
    return { scale: 0, offsetX: 0, offsetY: 0, containerWidth, containerHeight }
  }
  const scale = Math.min(containerWidth / naturalWidth, containerHeight / naturalHeight)
  return {
    scale,
    offsetX: (containerWidth - naturalWidth * scale) / 2,
    offsetY: (containerHeight - naturalHeight * scale) / 2,
    containerWidth,
    containerHeight,
  }
}

export function scaleBoundingBox(box: BoundingBox, fit: ImageFit) {
  if (fit.scale === 0 || fit.containerWidth <= 0 || fit.containerHeight <= 0) {
    return { left: 0, top: 0, width: 0, height: 0 }
  }
  return {
    left: ((fit.offsetX + box.x * fit.scale) / fit.containerWidth) * 100,
    top: ((fit.offsetY + box.y * fit.scale) / fit.containerHeight) * 100,
    width: (box.width * fit.scale / fit.containerWidth) * 100,
    height: (box.height * fit.scale / fit.containerHeight) * 100,
  }
}
