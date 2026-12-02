// ---------------------------------------------------------------------------
// Rendering: composite selected corpus units into the output, plus the
// descriptor-space scatter plot.
// ---------------------------------------------------------------------------
import { buildMask, D, plotValue } from './features.js';

const MASK_RES = 128;

export function makeMaskCanvas(shape, softness) {
  const m = buildMask(shape, softness, MASK_RES);
  const c = document.createElement('canvas');
  c.width = c.height = MASK_RES;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(MASK_RES, MASK_RES);
  for (let i = 0; i < m.length; i++) {
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = 255;
    img.data[i * 4 + 3] = Math.round(m[i] * 255);
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

export function renderOrder(mode, grains, match, rng) {
  const G = grains.G, idx = Array.from({ length: G }, (_, i) => i);
  switch (mode) {
    case 'random':
      for (let i = G - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      return idx;
    case 'large':   return idx.sort((a, b) => grains.size[b] - grains.size[a] || a - b);
    case 'worst':   return idx.sort((a, b) => match.dist[b] - match.dist[a]);
    case 'best':    return idx.sort((a, b) => match.dist[a] - match.dist[b]);
    case 'radial': {
      let cx = 0, cy = 0;
      for (let i = 0; i < G; i++) { cx += grains.x[i]; cy += grains.y[i]; }
      cx /= G || 1; cy /= G || 1;
      const r = (i) => Math.hypot(grains.x[i] - cx, grains.y[i] - cy);
      return idx.sort((a, b) => r(b) - r(a));
    }
    case 'raster':
    default:
      return idx.sort((a, b) => grains.y[a] - grains.y[b] || grains.x[a] - grains.x[b]);
  }
}

/**
 * Draw the mosaic into ctx (sized W*scale × H*scale).
 * S: app state (corpus, units, grains, match, target, mask). P: params.
 */
export async function renderMosaic(ctx, S, P, scale, order, ctl) {
  const { grains, match, units, corpus, target } = S;
  const W = target.canvas.width * scale, H = target.canvas.height * scale;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1;
  ctx.clearRect(0, 0, W, H);
  if (P.background === 'black' || P.background === 'white') {
    ctx.fillStyle = P.background === 'black' ? '#000' : '#fff';
    ctx.fillRect(0, 0, W, H);
  } else if (P.background === 'target') {
    ctx.drawImage(target.canvas, 0, 0, W, H);
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  let maxS = 4;
  for (let i = 0; i < grains.G; i++) maxS = Math.max(maxS, grains.size[i]);
  const T = Math.ceil(maxS * scale) + 2;
  const tmp = document.createElement('canvas');
  tmp.width = tmp.height = T;
  const tc = tmp.getContext('2d', { willReadFrequently: P.colourMode !== 'off' && P.colourAmt > 0 });
  tc.imageSmoothingEnabled = true;
  tc.imageSmoothingQuality = 'high';

  const correct = P.colourMode !== 'off' && P.colourAmt > 0;
  const amt = P.colourAmt;
  let t0 = performance.now();

  ctx.globalAlpha = P.grainOpacity;
  ctx.globalCompositeOperation = P.grainBlend;

  for (let n = 0; n < order.length; n++) {
    const g = order[n], u = match.chosen[g];
    const size = grains.size[g] * scale;
    const s = Math.max(1, Math.ceil(size));
    const img = corpus[units.img[u]].canvas;
    const t = units.t[u], side = units.side[u];

    tc.globalCompositeOperation = 'source-over';
    tc.setTransform(1, 0, 0, 1, 0, 0);
    tc.clearRect(0, 0, s, s);
    tc.translate(s / 2, s / 2);
    tc.rotate((t & 3) * Math.PI / 2);
    if (t >> 2) tc.scale(-1, 1);
    tc.drawImage(img, units.sx[u], units.sy[u], side, side, -s / 2, -s / 2, s, s);
    tc.setTransform(1, 0, 0, 1, 0, 0);

    if (correct) {
      const id = tc.getImageData(0, 0, s, s), d = id.data;
      const g3 = g * 3, u3 = u * 3;
      let dr, dg, db;
      if (P.colourMode === 'luma') {
        const yt = 0.299 * grains.rgb[g3] + 0.587 * grains.rgb[g3 + 1] + 0.114 * grains.rgb[g3 + 2];
        const yu = 0.299 * units.rgb[u3] + 0.587 * units.rgb[u3 + 1] + 0.114 * units.rgb[u3 + 2];
        dr = dg = db = amt * (yt - yu);
      } else {
        dr = amt * (grains.rgb[g3] - units.rgb[u3]);
        dg = amt * (grains.rgb[g3 + 1] - units.rgb[u3 + 1]);
        db = amt * (grains.rgb[g3 + 2] - units.rgb[u3 + 2]);
      }
      for (let p = 0; p < d.length; p += 4) { d[p] += dr; d[p + 1] += dg; d[p + 2] += db; }
      tc.putImageData(id, 0, 0);
    }

    tc.globalCompositeOperation = 'destination-in';
    tc.drawImage(S.maskCanvas, 0, 0, s, s);

    const cx = grains.x[g] * scale, cy = grains.y[g] * scale, a = grains.angle[g];
    if (a) {
      ctx.setTransform(Math.cos(a), Math.sin(a), -Math.sin(a), Math.cos(a), cx, cy);
      ctx.drawImage(tmp, 0, 0, s, s, -size / 2, -size / 2, size, size);
    } else {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(tmp, 0, 0, s, s, cx - size / 2, cy - size / 2, size, size);
    }

    if (ctl && (n & 63) === 0 && performance.now() - t0 > 30) {
      await ctl.tick(n / order.length);
      t0 = performance.now();
    }
  }

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (P.overlayMode !== 'none' && P.overlayAmt > 0) {
    ctx.globalAlpha = P.overlayAmt;
    ctx.globalCompositeOperation = P.overlayMode === 'normal' ? 'source-over' : P.overlayMode;
    ctx.drawImage(target.canvas, 0, 0, W, H);
  }
  ctx.restore();
}

/** Scatter of corpus units (and optionally target grains) in two descriptor dims. */
export function drawScatter(canvas, S, xi, yi, showGrains) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height, pad = 46;
  const css = getComputedStyle(document.documentElement);
  ctx.fillStyle = css.getPropertyValue('--bg-2').trim() || '#111';
  ctx.fillRect(0, 0, W, H);
  if (!S.units) return;
  const N = S.units.N, uf = S.units.feat;
  const gr = S.grains, gfe = gr?.feat;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const acc = (f, n) => {
    for (let i = 0; i < n; i++) {
      const x = plotValue(f, i * D, xi), y = plotValue(f, i * D, yi);
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
    }
  };
  acc(uf, N);
  if (showGrains && gfe) acc(gfe, gr.G);
  const sx = (v) => pad + ((v - minX) / (maxX - minX || 1)) * (W - pad * 1.5);
  const sy = (v) => H - pad - ((v - minY) / (maxY - minY || 1)) * (H - pad * 1.5);

  // axes
  ctx.strokeStyle = css.getPropertyValue('--line').trim() || '#333';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad, pad / 2); ctx.lineTo(pad, H - pad); ctx.lineTo(W - pad / 2, H - pad); ctx.stroke();
  ctx.fillStyle = css.getPropertyValue('--fg-2').trim() || '#888';
  ctx.font = '11px ui-monospace, monospace';
  ctx.fillText(minX.toFixed(1), pad, H - pad + 16);
  ctx.textAlign = 'right'; ctx.fillText(maxX.toFixed(1), W - pad / 2, H - pad + 16);
  ctx.fillText(maxY.toFixed(1), pad - 6, pad / 2 + 8); ctx.fillText(minY.toFixed(1), pad - 6, H - pad);
  ctx.textAlign = 'left';

  if (showGrains && gfe) {
    ctx.fillStyle = 'rgba(255,255,255,0.10)';
    for (let i = 0; i < gr.G; i++) {
      ctx.fillRect(sx(plotValue(gfe, i * D, xi)) - 1, sy(plotValue(gfe, i * D, yi)) - 1, 2, 2);
    }
  }
  const usage = S.match?.usage;
  for (let u = 0; u < N; u++) {
    const r = S.units.rgb[u * 3] | 0, g = S.units.rgb[u * 3 + 1] | 0, b = S.units.rgb[u * 3 + 2] | 0;
    const used = usage ? usage[u] : 0;
    const rad = usage ? (used ? 2 + Math.min(6, Math.sqrt(used)) : 1.5) : 2.5;
    ctx.globalAlpha = usage && !used ? 0.35 : 0.95;
    ctx.fillStyle = `rgb(${r},${g},${b})`;
    ctx.beginPath();
    ctx.arc(sx(plotValue(uf, u * D, xi)), sy(plotValue(uf, u * D, yi)), rad, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}
