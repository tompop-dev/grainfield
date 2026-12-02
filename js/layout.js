// ---------------------------------------------------------------------------
// Grain layouts: where on the target each grain sits, how big, at what angle.
// ---------------------------------------------------------------------------

/** Seeded PRNG (mulberry32). */
export function makeRng(seed) {
  let a = (seed >>> 0) || 1;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffle(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = arr[i]; arr[i] = arr[j]; arr[j] = t;
  }
  return arr;
}

/** Summed-area tables of luminance and luminance² for fast local variance. */
export function buildSAT(level) {
  const { w, h, data } = level;
  const W = w + 1;
  const s1 = new Float64Array(W * (h + 1)), s2 = new Float64Array(W * (h + 1));
  for (let y = 0; y < h; y++) {
    let r1 = 0, r2 = 0;
    for (let x = 0; x < w; x++) {
      const p = (y * w + x) * 4;
      const l = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
      r1 += l; r2 += l * l;
      s1[(y + 1) * W + x + 1] = s1[y * W + x + 1] + r1;
      s2[(y + 1) * W + x + 1] = s2[y * W + x + 1] + r2;
    }
  }
  return { w, h, s1, s2 };
}

function localStd(sat, x, y, c) {
  const W = sat.w + 1;
  const x0 = Math.max(0, Math.floor(x)), y0 = Math.max(0, Math.floor(y));
  const x1 = Math.min(sat.w, Math.ceil(x + c)), y1 = Math.min(sat.h, Math.ceil(y + c));
  const n = (x1 - x0) * (y1 - y0);
  if (n <= 0) return 0;
  const box = (s) => s[y1 * W + x1] - s[y0 * W + x1] - s[y1 * W + x0] + s[y0 * W + x0];
  const m = box(sat.s1) / n;
  return Math.sqrt(Math.max(0, box(sat.s2) / n - m * m));
}

/**
 * p: { layout, size, minSize, detail, overlap, jitter, sizeVar, rotJitter }
 * Returns { G, x, y, size, angle } (typed arrays).
 */
export function makeGrains(p, W, H, rng, sat) {
  const xs = [], ys = [], ss = [], as = [];
  const keep = 1 - p.overlap;
  const rot = (p.rotJitter * Math.PI) / 180;

  const push = (x, y, size, hop) => {
    if (p.jitter > 0) {
      x += (rng() * 2 - 1) * p.jitter * hop;
      y += (rng() * 2 - 1) * p.jitter * hop;
    }
    if (p.sizeVar > 0) size *= Math.exp((rng() * 2 - 1) * p.sizeVar * 0.9);
    xs.push(x); ys.push(y); ss.push(Math.max(2, size));
    as.push(rot > 0 ? (rng() * 2 - 1) * rot : 0);
  };

  const size = p.size, hop = Math.max(1, size * keep);

  switch (p.layout) {
    case 'hex': {
      const rowH = hop * 0.8660254;
      let row = 0;
      for (let y = rowH / 2; y - rowH / 2 < H; y += rowH, row++) {
        const off = row & 1 ? hop / 2 : 0;
        for (let x = hop / 2 - off; x - hop / 2 < W; x += hop) push(x, y, size * (p.shape === 'hexagon' ? 1.1547 : 1), hop);
      }
      break;
    }
    case 'scatter': {
      const n = Math.ceil((W * H) / (hop * hop));
      for (let i = 0; i < n; i++) push(rng() * W, rng() * H, size, hop);
      break;
    }
    case 'quadtree': {
      // Grain size = largest grain; split cells where the target is busy.
      const minSize = Math.min(p.minSize, size);
      const sx = sat.w / W; // SAT may be on a different scale than output
      const rec = (x, y, cell) => {
        const half = cell / 2;
        if (half / keep >= minSize && localStd(sat, x * sx, y * sx, cell * sx) > p.detail) {
          rec(x, y, half); rec(x + half, y, half); rec(x, y + half, half); rec(x + half, y + half, half);
        } else {
          push(x + cell / 2, y + cell / 2, cell / keep, cell);
        }
      };
      for (let y = 0; y < H; y += hop) for (let x = 0; x < W; x += hop) rec(x, y, hop);
      break;
    }
    case 'grid':
    default:
      for (let y = hop / 2; y - hop / 2 < H; y += hop)
        for (let x = hop / 2; x - hop / 2 < W; x += hop) push(x, y, size, hop);
  }

  return {
    G: xs.length,
    x: Float32Array.from(xs), y: Float32Array.from(ys),
    size: Float32Array.from(ss), angle: Float32Array.from(as),
  };
}
