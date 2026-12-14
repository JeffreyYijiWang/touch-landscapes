export const BASE_SPAN = 300;
export function worldSettings(multiplier = 100) {
  const scale = Math.max(1, Math.min(10000, Number(multiplier) || 100));
  return {scale, span: BASE_SPAN * scale, far: 3000 * scale,
    orbitDistance: 1000 * scale, travelSpeed: 24 * Math.sqrt(scale)};
}
export function renderRatio(width, height, dpr, requested, maxTexture = 8192) {
  // Bound actual drawing-buffer dimensions and total pixels, even on 4K/HiDPI.
  return Math.max(.25, Math.min(Math.min(dpr || 1, 2) * requested,
    Math.sqrt(8_000_000 / Math.max(1, width * height)),
    maxTexture / Math.max(width, height)));
}
