// ---------------------------------------------------------------------------
// Weighted k-nearest-neighbour unit selection.
//
// Features are normalised per group (so a 9-dim group does not drown a 1-dim
// one), multiplied by sqrt(user weight), and packed down to the active dims.
// Search is exact brute force with partial-distance early exit, which is
// fast enough for tens of thousands of grains × units in plain JS and — unlike
// a tree — lets us re-rank candidates with usage-dependent penalties.
// ---------------------------------------------------------------------------
import { D, GROUPS } from './features.js';

export class Cancelled extends Error {}

export function buildScaling(unitFeat, N, weights) {
  const mean = new Float64Array(D), vari = new Float64Array(D);
  for (let u = 0; u < N; u++) for (let d = 0; d < D; d++) mean[d] += unitFeat[u * D + d];
  for (let d = 0; d < D; d++) mean[d] /= Math.max(1, N);
  for (let u = 0; u < N; u++) for (let d = 0; d < D; d++) {
    const v = unitFeat[u * D + d] - mean[d]; vari[d] += v * v;
  }
  for (let d = 0; d < D; d++) vari[d] /= Math.max(1, N - 1);

  const active = [], factors = [];
  let sumW = 0;
  for (const g of GROUPS) {
    const w = weights[g.id] ?? 0;
    if (w <= 0) continue;
    let mv = 0;
    for (const d of g.dims) mv += vari[d];
    const scale = Math.sqrt(mv / g.dims.length) + 1e-6;
    const f = Math.sqrt(w / g.dims.length) / scale;
    for (const d of g.dims) { active.push(d); factors.push(f); }
    sumW += w;
  }
  return { active, factors, Da: active.length, sumW, ref: Math.sqrt(2 * Math.max(sumW, 1e-6)) };
}

export function project(feat, n, sc) {
  const out = new Float32Array(n * sc.Da);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < sc.Da; j++) out[i * sc.Da + j] = feat[i * D + sc.active[j]] * sc.factors[j];
  }
  return out;
}

/**
 * gF: projected grain features (G×Da), uF: projected unit features (N×Da).
 * opts: { k, temperature, repeat, radius (grain sizes), rng, gx, gy, gs, ref }
 * ctl.tick(progress) — awaits a yield and throws Cancelled when superseded.
 */
export async function match(gF, G, uF, N, Da, opts, ctl) {
  const { k, temperature, repeat, radius, rng, gx, gy, gs, ref } = opts;
  const penalised = repeat > 0 || radius > 0;
  const C = Math.max(1, Math.min(N, k + (penalised ? 24 : 0)));
  const chosen = new Int32Array(G), dist = new Float32Array(G), usage = new Uint32Array(N);
  const lastX = new Float32Array(N).fill(NaN), lastY = new Float32Array(N).fill(NaN);
  const order = new Uint32Array(G);
  for (let i = 0; i < G; i++) order[i] = i;
  for (let i = G - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); const t = order[i]; order[i] = order[j]; order[j] = t; }

  const td = new Float64Array(C), ti = new Int32Array(C);
  const sc = new Float64Array(C), si = new Int32Array(C), raw = new Float64Array(C);
  const penUse = repeat * ref * 0.12;
  const tau = Math.max(1e-6, temperature * ref * 0.12);
  let t0 = performance.now();

  for (let oi = 0; oi < G; oi++) {
    const g = order[oi], gb = g * Da;
    let cnt = 0, worst = Infinity;
    for (let u = 0; u < N; u++) {
      const ub = u * Da;
      let d = 0;
      for (let j = 0; j < Da; j++) {
        const df = gF[gb + j] - uF[ub + j];
        d += df * df;
        if (d >= worst) break;
      }
      if (d < worst) {
        let p = cnt < C ? cnt++ : C - 1;
        while (p > 0 && td[p - 1] > d) { td[p] = td[p - 1]; ti[p] = ti[p - 1]; p--; }
        td[p] = d; ti[p] = u;
        if (cnt === C) worst = td[C - 1];
      }
    }

    // Re-rank with penalties (usage count + spatial exclusion zone)
    const r = radius * gs[g], r2 = r * r;
    for (let c = 0; c < cnt; c++) {
      const u = ti[c];
      raw[c] = Math.sqrt(td[c]);
      let s = raw[c] + penUse * usage[u];
      if (r2 > 0 && lastX[u] === lastX[u]) {
        const dx = lastX[u] - gx[g], dy = lastY[u] - gy[g];
        if (dx * dx + dy * dy < r2) s += 1e9;
      }
      sc[c] = s; si[c] = c;
    }
    // insertion sort the small candidate list by score
    for (let a = 1; a < cnt; a++) {
      const v = sc[a], vi = si[a];
      let b = a - 1;
      while (b >= 0 && sc[b] > v) { sc[b + 1] = sc[b]; si[b + 1] = si[b]; b--; }
      sc[b + 1] = v; si[b + 1] = vi;
    }

    const kk = Math.min(k, cnt);
    let pick = 0;
    if (kk > 1 && temperature > 0) {
      let tot = 0;
      const w = new Float64Array(kk);
      for (let c = 0; c < kk; c++) { w[c] = Math.exp(-(sc[c] - sc[0]) / tau); tot += w[c]; }
      let x = rng() * tot;
      for (pick = 0; pick < kk - 1; pick++) { x -= w[pick]; if (x <= 0) break; }
    }
    const c = si[pick], u = ti[c];
    chosen[g] = u; dist[g] = raw[c];
    usage[u]++; lastX[u] = gx[g]; lastY[u] = gy[g];

    if ((oi & 31) === 0 && performance.now() - t0 > 30) {
      await ctl.tick(oi / G);
      t0 = performance.now();
    }
  }
  return { chosen, dist, usage };
}
