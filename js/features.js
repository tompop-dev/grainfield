// ---------------------------------------------------------------------------
// Descriptor analysis: image pyramids, rotated window sampling, shape masks
// and the per-grain feature vector.
// ---------------------------------------------------------------------------

/** Analysis grid resolution (A x A samples per grain / unit). */
export const A = 16;

/** Feature groups. Each group gets one user weight; dims are indices into the vector. */
export const GROUPS = [
  { id: 'lum',  name: 'Brightness',    dims: [0],                         def: 1.0,
    hint: 'Mean lightness (CIELAB L*)' },
  { id: 'col',  name: 'Colour',        dims: [1, 2],                      def: 1.0,
    hint: 'Mean a*/b* — hue and chroma' },
  { id: 'con',  name: 'Contrast',      dims: [3],                         def: 0.4,
    hint: 'Std-dev of lightness inside the grain' },
  { id: 'edge', name: 'Edge energy',   dims: [4],                         def: 0.3,
    hint: 'Mean gradient magnitude — busy vs smooth' },
  { id: 'ori',  name: 'Orientation',   dims: [5, 6],                      def: 0.3,
    hint: 'Dominant edge direction and its coherence' },
  { id: 'str',  name: 'Structure',     dims: [7, 8, 9, 10, 11, 12, 13, 14, 15], def: 0.6,
    hint: '3×3 lightness layout — where the light/dark sits' },
  { id: 'clay', name: 'Colour layout', dims: [16, 17, 18, 19, 20, 21, 22, 23], def: 0.3,
    hint: '2×2 colour layout — where the hues sit' },
];

export const D = 24;

/** Human names for the first few dims (used by the descriptor-space plot). */
export const PLOT_DIMS = [
  { i: 0, name: 'Brightness L*' },
  { i: 1, name: 'a* (green → red)' },
  { i: 2, name: 'b* (blue → yellow)' },
  { i: 3, name: 'Contrast' },
  { i: 4, name: 'Edge energy' },
  { i: 5, name: 'Orientation cos 2θ' },
  { i: 6, name: 'Orientation sin 2θ' },
  { i: -1, name: 'Chroma' },
  { i: -2, name: 'Hue angle' },
];

export function plotValue(feat, base, i) {
  if (i >= 0) return feat[base + i];
  const a = feat[base + 1], b = feat[base + 2];
  return i === -1 ? Math.hypot(a, b) : Math.atan2(b, a);
}

// ---------------------------------------------------------------- colour ---
const LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
const labF = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);

// ---------------------------------------------------------------- pyramid ---
/** Box-filtered mip pyramid of an image so sampling is alias-free at any grain size. */
export function buildPyramid(canvas) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  let w = canvas.width, h = canvas.height;
  let data = ctx.getImageData(0, 0, w, h).data;
  const levels = [{ w, h, data }];
  while (Math.min(w, h) >= 16 && levels.length < 12) {
    const w2 = w >> 1, h2 = h >> 1;
    const d2 = new Uint8ClampedArray(w2 * h2 * 4);
    for (let y = 0; y < h2; y++) {
      const r0 = (2 * y) * w * 4, r1 = (2 * y + 1) * w * 4;
      for (let x = 0; x < w2; x++) {
        const a = r0 + 8 * x, b = r1 + 8 * x, o = (y * w2 + x) * 4;
        for (let c = 0; c < 4; c++) {
          d2[o + c] = (data[a + c] + data[a + 4 + c] + data[b + c] + data[b + 4 + c] + 2) >> 2;
        }
      }
    }
    levels.push({ w: w2, h: h2, data: d2 });
    w = w2; h = h2; data = d2;
  }
  return levels;
}

/**
 * Sample an A×A window from a pyramid.
 * (cx, cy): window centre in level-0 pixel space.
 * m = [m00, m01, m10, m11]: maps normalised local coords (u, v) ∈ [-0.5, 0.5]
 *   to level-0 pixel offsets. Encodes size, rotation and flips.
 * out: Float32Array(A*A*3) of 0..255 RGB.
 */
export function sampleWindow(pyr, cx, cy, m, out) {
  const side = Math.hypot(m[0], m[2]);
  const spacing = side / (A * 2);              // 2×2 supersampling per cell
  let L = spacing > 1 ? Math.floor(Math.log2(spacing)) : 0;
  if (L > pyr.length - 1) L = pyr.length - 1;
  const lv = pyr[L], s = 1 << L, w = lv.w, h = lv.h, d = lv.data;
  const inv = 1 / s;
  let o = 0;
  for (let j = 0; j < A; j++) {
    for (let i = 0; i < A; i++) {
      let r = 0, g = 0, b = 0;
      for (let sj = 0; sj < 2; sj++) {
        const v = (j + 0.25 + 0.5 * sj) / A - 0.5;
        for (let si = 0; si < 2; si++) {
          const u = (i + 0.25 + 0.5 * si) / A - 0.5;
          const x = (cx + m[0] * u + m[1] * v) * inv - 0.5;
          const y = (cy + m[2] * u + m[3] * v) * inv - 0.5;
          let x0 = Math.floor(x), y0 = Math.floor(y);
          const fx = x - x0, fy = y - y0;
          let x1 = x0 + 1, y1 = y0 + 1;
          if (x0 < 0) x0 = 0; else if (x0 > w - 1) x0 = w - 1;
          if (x1 < 0) x1 = 0; else if (x1 > w - 1) x1 = w - 1;
          if (y0 < 0) y0 = 0; else if (y0 > h - 1) y0 = h - 1;
          if (y1 < 0) y1 = 0; else if (y1 > h - 1) y1 = h - 1;
          const p00 = (y0 * w + x0) * 4, p10 = (y0 * w + x1) * 4;
          const p01 = (y1 * w + x0) * 4, p11 = (y1 * w + x1) * 4;
          const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
          r += d[p00] * w00 + d[p10] * w10 + d[p01] * w01 + d[p11] * w11;
          g += d[p00 + 1] * w00 + d[p10 + 1] * w10 + d[p01 + 1] * w01 + d[p11 + 1] * w11;
          b += d[p00 + 2] * w00 + d[p10 + 2] * w10 + d[p01 + 2] * w01 + d[p11 + 2] * w11;
        }
      }
      out[o++] = r * 0.25; out[o++] = g * 0.25; out[o++] = b * 0.25;
    }
  }
}

/** Matrix for a target grain of `size` px rotated by `angle` rad. */
export function grainMatrix(size, angle) {
  const c = Math.cos(angle) * size, s = Math.sin(angle) * size;
  return [c, -s, s, c];
}

/**
 * Matrix for a corpus unit of `side` px with transform t (0..7):
 * k = t & 3 quarter-turns, flip = t >> 2 horizontal mirror.
 * The renderer draws p = R(kπ/2)·F·s, so sampling uses s = F·R(-kπ/2)·p.
 */
export function unitMatrix(side, t) {
  const phi = (t & 3) * Math.PI / 2;
  const c = Math.round(Math.cos(phi)), s = Math.round(Math.sin(phi));
  const f = (t >> 2) ? -1 : 1;
  return [f * c * side, f * s * side, -s * side, c * side];
}

// ---------------------------------------------------------------- shapes ---
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

/** Signed distance (negative inside) for each grain shape, x,y ∈ [-1, 1], y down. */
export function shapeSDF(shape, x, y) {
  switch (shape) {
    case 'circle': return Math.hypot(x, y) - 1;
    case 'diamond': return (Math.abs(x) + Math.abs(y) - 1) * Math.SQRT1_2;
    case 'hexagon': {
      const kx = -0.866025404, ky = 0.5, kz = 0.577350269, r = 0.866025404;
      let px = Math.abs(y), py = Math.abs(x); // pointy-top
      const dt = 2 * Math.min(kx * px + ky * py, 0);
      px -= dt * kx; py -= dt * ky;
      px -= clamp(px, -kz * r, kz * r); py -= r;
      return Math.hypot(px, py) * Math.sign(py);
    }
    case 'triangle': {
      const k = Math.sqrt(3), r = 0.866025404;
      let px = Math.abs(x) - r, py = -y + 0.25 + r / k;
      if (px + k * py > 0) { const nx = (px - k * py) / 2, ny = (-k * px - py) / 2; px = nx; py = ny; }
      px -= clamp(px, -2 * r, 0);
      return -Math.hypot(px, py) * Math.sign(py);
    }
    case 'stroke': { const b = 0.34; return (Math.hypot(x, y / b) - 1) * b; }
    case 'square':
    default: {
      const qx = Math.abs(x) - 1, qy = Math.abs(y) - 1;
      return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0);
    }
  }
}

/** Alpha mask (res×res) with a feather that sits fully inside the shape. */
export function buildMask(shape, softness, res) {
  const out = new Float32Array(res * res);
  const w = Math.max(softness, 2 / res);
  for (let j = 0; j < res; j++) {
    for (let i = 0; i < res; i++) {
      const x = ((i + 0.5) / res) * 2 - 1, y = ((j + 0.5) / res) * 2 - 1;
      const d = shapeSDF(shape, x, y) + w / 2;
      const t = clamp(0.5 - d / w, 0, 1);
      out[j * res + i] = t * t * (3 - 2 * t);
    }
  }
  return out;
}

// --------------------------------------------------------------- features ---
const tL = new Float32Array(A * A), tA = new Float32Array(A * A), tB = new Float32Array(A * A);
const blk3 = Array.from({ length: A }, (_, i) => Math.floor((i * 3) / A));
const blk2 = Array.from({ length: A }, (_, i) => (i < A / 2 ? 0 : 1));

/**
 * Compute the D-dim descriptor for one A×A RGB window, weighted by `mask`.
 * Writes features to out[off..off+D) and the masked mean RGB to rgbOut[rOff..rOff+3).
 */
export function computeFeatures(rgb, mask, out, off, rgbOut, rOff) {
  let sw = 0, sL = 0, sa = 0, sb = 0, sR = 0, sG = 0, sBl = 0;
  for (let p = 0, q = 0; p < A * A; p++, q += 3) {
    const R = rgb[q], G = rgb[q + 1], B = rgb[q + 2];
    const r = LIN[R | 0], g = LIN[G | 0], b = LIN[B | 0];
    const X = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047;
    const Y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const Z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883;
    const fx = labF(X), fy = labF(Y), fz = labF(Z);
    const L = 116 * fy - 16, a = 500 * (fx - fy), bb = 200 * (fy - fz);
    tL[p] = L; tA[p] = a; tB[p] = bb;
    const w = mask[p];
    sw += w; sL += w * L; sa += w * a; sb += w * bb;
    sR += w * R; sG += w * G; sBl += w * B;
  }
  sw = sw || 1e-6;
  const mL = sL / sw, mA = sa / sw, mB = sb / sw;
  rgbOut[rOff] = sR / sw; rgbOut[rOff + 1] = sG / sw; rgbOut[rOff + 2] = sBl / sw;

  let vL = 0;
  for (let p = 0; p < A * A; p++) { const d = tL[p] - mL; vL += mask[p] * d * d; }

  // Gradients → edge energy + doubled-angle orientation (axial, so 0° ≡ 180°)
  let sMag = 0, sW2 = 0, oc = 0, os = 0;
  for (let j = 1; j < A - 1; j++) {
    for (let i = 1; i < A - 1; i++) {
      const p = j * A + i, w = mask[p];
      if (w <= 0) continue;
      const gx = (tL[p + 1] - tL[p - 1]) * 0.5, gy = (tL[p + A] - tL[p - A]) * 0.5;
      const m2 = gx * gx + gy * gy;
      sW2 += w;
      if (m2 < 1e-9) continue;
      const m = Math.sqrt(m2);
      sMag += w * m;
      oc += (w * (gx * gx - gy * gy)) / m;
      os += (w * 2 * gx * gy) / m;
    }
  }

  // Block layouts
  const b3w = new Float32Array(9), b3L = new Float32Array(9);
  const b2w = new Float32Array(4), b2a = new Float32Array(4), b2b = new Float32Array(4);
  for (let j = 0; j < A; j++) {
    for (let i = 0; i < A; i++) {
      const p = j * A + i, w = mask[p];
      const k3 = blk3[j] * 3 + blk3[i], k2 = blk2[j] * 2 + blk2[i];
      b3w[k3] += w; b3L[k3] += w * tL[p];
      b2w[k2] += w; b2a[k2] += w * tA[p]; b2b[k2] += w * tB[p];
    }
  }

  out[off] = mL;
  out[off + 1] = mA;
  out[off + 2] = mB;
  out[off + 3] = Math.sqrt(vL / sw);
  out[off + 4] = sW2 > 0 ? sMag / sW2 : 0;
  out[off + 5] = oc / (sMag + 1e-6);
  out[off + 6] = os / (sMag + 1e-6);
  const minW = 0.5; // blocks almost entirely masked out contribute "no deviation"
  for (let k = 0; k < 9; k++) out[off + 7 + k] = b3w[k] > minW ? b3L[k] / b3w[k] - mL : 0;
  for (let k = 0; k < 4; k++) {
    out[off + 16 + k * 2] = b2w[k] > minW ? b2a[k] / b2w[k] - mA : 0;
    out[off + 17 + k * 2] = b2w[k] > minW ? b2b[k] / b2w[k] - mB : 0;
  }
}
