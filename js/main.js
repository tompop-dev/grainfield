// ---------------------------------------------------------------------------
// Grainfield — UI and pipeline.
//
//   corpus images ──► units (crops × transforms) ──► descriptors ─┐
//                                                                 ├─► weighted k-NN ─► render
//   target image ───► grain layout ──────────────► descriptors ──┘
//
// Each stage is cached by a key of the parameters it depends on, so changing
// a render setting never re-matches and changing a weight never re-analyses.
// ---------------------------------------------------------------------------
import {
  A, D, GROUPS, PLOT_DIMS, buildPyramid, sampleWindow, computeFeatures,
  grainMatrix, unitMatrix, buildMask,
} from './features.js';
import { makeRng, shuffle, makeGrains, buildSAT } from './layout.js';
import { buildScaling, project, match, Cancelled } from './knn.js';
import { makeMaskCanvas, renderMosaic, renderOrder, drawScatter } from './render.js';
import { demoCorpus, demoTarget } from './demo.js';

const $ = (s) => document.querySelector(s);
const pct = (v) => `${Math.round(v * 100)}%`;
const px = (v) => `${v}px`;

// --------------------------------------------------------------- params ---
// stage: which pipeline stage a change invalidates — corpus > grains > match > render
const SPEC = [
  { id: 'corpusRes', sec: 'corpus', label: 'Corpus resolution', type: 'select', stage: 'load', value: '512',
    opts: [['256', '256 px'], ['512', '512 px'], ['1024', '1024 px']],
    hint: 'Longest side kept for each corpus image. Applies to images added after changing it.' },
  { id: 'sliceMode', sec: 'corpus', label: 'Units', type: 'select', stage: 'corpus', value: 'grid',
    opts: [['whole', 'Whole images'], ['grid', 'Sliced into grains']],
    hint: 'Whole images = classic photomosaic. Sliced = every image is cut into many candidate units, like segmenting audio into grains.' },
  { id: 'slices', sec: 'corpus', label: 'Slices per short side', type: 'range', stage: 'corpus', value: 4, min: 1, max: 16, step: 1,
    showIf: (P) => P.sliceMode === 'grid', hint: 'How finely each corpus image is cut.' },
  { id: 'scales', sec: 'corpus', label: 'Scale levels', type: 'range', stage: 'corpus', value: 2, min: 1, max: 3, step: 1,
    showIf: (P) => P.sliceMode === 'grid', hint: 'Also slice at 2× and 4× finer, so units come from several zoom levels.' },
  { id: 'sliceOverlap', sec: 'corpus', label: 'Slice overlap', type: 'range', stage: 'corpus', value: 0.25, min: 0, max: 0.75, step: 0.05, fmt: pct,
    showIf: (P) => P.sliceMode === 'grid', hint: 'Overlapping slices give more, slightly shifted, candidate units.' },
  { id: 'augment', sec: 'corpus', label: 'Transforms', type: 'select', stage: 'corpus', value: 'mirror',
    opts: [['none', 'None'], ['mirror', 'Mirror (×2)'], ['rot', 'Rotations (×4)'], ['all', 'Rotations + mirror (×8)']],
    hint: 'Adds flipped/rotated copies of every unit. More variety, especially for edges and orientation.' },
  { id: 'maxUnits', sec: 'corpus', label: 'Max units', type: 'range', stage: 'corpus', value: 12000, min: 500, max: 50000, step: 500,
    hint: 'Random subsample cap. Matching time scales with units × grains.' },

  { id: 'outW', sec: 'target', label: 'Output width', type: 'range', stage: 'grains', value: 1000, min: 300, max: 2400, step: 50, fmt: px,
    hint: 'Width of the synthesised image. Grain sizes are in output pixels.' },

  { id: 'layout', sec: 'grains', label: 'Layout', type: 'select', stage: 'grains', value: 'grid',
    opts: [['grid', 'Square grid'], ['hex', 'Hex grid'], ['scatter', 'Random scatter'], ['quadtree', 'Adaptive quadtree']],
    hint: 'Quadtree uses small grains where the target is detailed and big ones where it is flat.' },
  { id: 'size', sec: 'grains', label: 'Grain size', type: 'range', stage: 'grains', value: 20, min: 3, max: 200, step: 1, fmt: px,
    hint: 'Grain size in output pixels (the largest size, in quadtree mode).' },
  { id: 'minSize', sec: 'grains', label: 'Smallest grain', type: 'range', stage: 'grains', value: 6, min: 2, max: 64, step: 1, fmt: px,
    showIf: (P) => P.layout === 'quadtree' },
  { id: 'detail', sec: 'grains', label: 'Split threshold', type: 'range', stage: 'grains', value: 14, min: 1, max: 80, step: 1,
    showIf: (P) => P.layout === 'quadtree', hint: 'Local brightness std-dev above which a cell is split. Lower = more small grains.' },
  { id: 'shape', sec: 'grains', label: 'Grain shape', type: 'select', stage: 'corpus', value: 'square',
    opts: [['square', 'Square'], ['circle', 'Circle'], ['hexagon', 'Hexagon'], ['diamond', 'Diamond'], ['triangle', 'Triangle'], ['stroke', 'Brush stroke']],
    hint: 'The window shape. Descriptors are computed inside the shape only, so changing it re-analyses the corpus.' },
  { id: 'softness', sec: 'grains', label: 'Edge softness', type: 'range', stage: 'corpus', value: 0, min: 0, max: 1, step: 0.01, fmt: pct,
    hint: 'Feathers the grain edge — like a window envelope in granular audio. 100% is a smooth bump.' },
  { id: 'overlap', sec: 'grains', label: 'Overlap', type: 'range', stage: 'grains', value: 0, min: 0, max: 0.9, step: 0.05, fmt: pct,
    hint: 'Grain spacing = size × (1 − overlap). Pair with softness for smooth, dense textures.' },
  { id: 'jitter', sec: 'grains', label: 'Position jitter', type: 'range', stage: 'grains', value: 0, min: 0, max: 1, step: 0.05, fmt: pct },
  { id: 'sizeVar', sec: 'grains', label: 'Size variation', type: 'range', stage: 'grains', value: 0, min: 0, max: 1, step: 0.05, fmt: pct },
  { id: 'rotJitter', sec: 'grains', label: 'Rotation jitter', type: 'range', stage: 'grains', value: 0, min: 0, max: 180, step: 1, fmt: (v) => `±${v}°` },
  { id: 'align', sec: 'grains', label: 'Orient to target edges', type: 'select', stage: 'grains', value: 'off',
    opts: [['off', 'Off'], ['on', 'On']],
    hint: 'Rotates each grain to follow the local edge direction of the target. Great with brush strokes.' },

  ...GROUPS.map((g) => ({
    id: `w_${g.id}`, sec: 'weights', label: g.name, type: 'range', stage: 'match', value: g.def,
    min: 0, max: 2, step: 0.05, fmt: (v) => v.toFixed(2), hint: g.hint, cls: 'weight',
  })),

  { id: 'k', sec: 'match', label: 'k (candidates)', type: 'range', stage: 'match', value: 1, min: 1, max: 32, step: 1,
    hint: 'Pick among the k nearest units instead of always the nearest.' },
  { id: 'temperature', sec: 'match', label: 'Randomness', type: 'range', stage: 'match', value: 0.4, min: 0, max: 1, step: 0.05, fmt: pct,
    showIf: (P) => P.k > 1, hint: '0 = always the best of the k; higher = more willing to pick worse matches.' },
  { id: 'repeat', sec: 'match', label: 'Repeat penalty', type: 'range', stage: 'match', value: 0.25, min: 0, max: 1, step: 0.05, fmt: pct,
    hint: 'Adds cost each time a unit is reused — spreads selection across the corpus.' },
  { id: 'radius', sec: 'match', label: 'No-repeat radius', type: 'range', stage: 'match', value: 1.5, min: 0, max: 12, step: 0.5,
    fmt: (v) => `${v} gr`, hint: 'A unit cannot reappear within this many grain-widths of its last use.' },
  { id: 'seed', sec: 'match', label: 'Seed', type: 'number', stage: 'grains', value: 1, min: 0, max: 99999,
    hint: 'Seeds jitter, scatter and selection randomness.' },

  { id: 'colourMode', sec: 'render', label: 'Colour transfer', type: 'select', stage: 'render', value: 'colour',
    opts: [['off', 'Off'], ['colour', 'Colour'], ['luma', 'Brightness only']],
    hint: 'Nudges each grain towards the mean colour of the target region it replaces.' },
  { id: 'colourAmt', sec: 'render', label: 'Transfer amount', type: 'range', stage: 'render', value: 0.25, min: 0, max: 1, step: 0.05, fmt: pct,
    showIf: (P) => P.colourMode !== 'off' },
  { id: 'grainOpacity', sec: 'render', label: 'Grain opacity', type: 'range', stage: 'render', value: 1, min: 0.05, max: 1, step: 0.05, fmt: pct },
  { id: 'grainBlend', sec: 'render', label: 'Grain blend', type: 'select', stage: 'render', value: 'source-over',
    opts: [['source-over', 'Normal'], ['lighter', 'Add'], ['screen', 'Screen'], ['multiply', 'Multiply'], ['overlay', 'Overlay'], ['difference', 'Difference'], ['lighten', 'Lighten'], ['darken', 'Darken']] },
  { id: 'order', sec: 'render', label: 'Draw order', type: 'select', stage: 'render', value: 'random',
    opts: [['raster', 'Raster'], ['random', 'Random'], ['large', 'Large first'], ['worst', 'Best matches on top'], ['best', 'Worst matches on top'], ['radial', 'Outside in']] },
  { id: 'background', sec: 'render', label: 'Background', type: 'select', stage: 'render', value: 'black',
    opts: [['black', 'Black'], ['white', 'White'], ['target', 'Target image'], ['transparent', 'Transparent']] },
  { id: 'overlayMode', sec: 'render', label: 'Target overlay', type: 'select', stage: 'render', value: 'none',
    opts: [['none', 'None'], ['normal', 'Normal'], ['soft-light', 'Soft light'], ['overlay', 'Overlay'], ['multiply', 'Multiply'], ['color', 'Colour'], ['luminosity', 'Luminosity']],
    hint: 'Blend the original back over the result — a "cheat" knob.' },
  { id: 'overlayAmt', sec: 'render', label: 'Overlay amount', type: 'range', stage: 'render', value: 0.3, min: 0, max: 1, step: 0.05, fmt: pct,
    showIf: (P) => P.overlayMode !== 'none' },
];

const DEFAULTS = Object.fromEntries(SPEC.map((s) => [s.id, s.value]));
const P = { ...DEFAULTS };

const PRESETS = {
  'Classic mosaic': {
    sliceMode: 'whole', augment: 'none', layout: 'grid', size: 22, shape: 'square', softness: 0, overlap: 0,
    w_lum: 1, w_col: 1, w_con: 0.2, w_edge: 0.1, w_ori: 0, w_str: 0.8, w_clay: 0.4, k: 1, repeat: 0.2, radius: 2,
    colourMode: 'colour', colourAmt: 0.3, order: 'raster',
  },
  'Granular cloud': {
    sliceMode: 'grid', slices: 4, scales: 2, augment: 'all', layout: 'scatter', size: 40, shape: 'circle', softness: 0.85,
    overlap: 0.75, jitter: 1, sizeVar: 0.5, rotJitter: 180, k: 6, temperature: 0.5, repeat: 0.3,
    colourMode: 'colour', colourAmt: 0.35, order: 'random',
  },
  'Painterly strokes': {
    sliceMode: 'grid', slices: 5, scales: 2, augment: 'all', layout: 'hex', size: 36, shape: 'stroke', softness: 0.35,
    overlap: 0.72, jitter: 0.5, sizeVar: 0.3, rotJitter: 8, align: 'on',
    w_lum: 1, w_col: 1, w_con: 0.3, w_edge: 0.3, w_ori: 1, w_str: 0.5, w_clay: 0.2, k: 4, temperature: 0.4,
    colourMode: 'colour', colourAmt: 0.4, order: 'random', repeat: 0.3, radius: 2,
  },
  'Adaptive detail': {
    sliceMode: 'grid', slices: 4, scales: 3, augment: 'mirror', layout: 'quadtree', size: 80, minSize: 6, detail: 12,
    shape: 'square', softness: 0.08, overlap: 0.15, w_str: 1, k: 1, repeat: 0.1,
    colourMode: 'colour', colourAmt: 0.25, order: 'large',
  },
  'Hex tiles': {
    sliceMode: 'grid', slices: 3, scales: 1, augment: 'rot', layout: 'hex', size: 24, shape: 'hexagon', softness: 0,
    overlap: 0, k: 1, repeat: 0.4, radius: 3, colourMode: 'colour', colourAmt: 0.2, order: 'raster',
  },
  'Glitch smear': {
    sliceMode: 'grid', slices: 8, scales: 1, augment: 'none', layout: 'scatter', size: 60, shape: 'stroke', softness: 0.1,
    overlap: 0.8, jitter: 1, sizeVar: 0.8, rotJitter: 0, align: 'off',
    w_lum: 1, w_col: 0.4, w_con: 0, w_edge: 0, w_ori: 0, w_str: 0, w_clay: 0, k: 12, temperature: 0.8,
    colourMode: 'luma', colourAmt: 0.5, grainBlend: 'lighten', order: 'random',
  },
};

// ---------------------------------------------------------------- state ---
const S = {
  corpus: [],            // [{ name, canvas, pyr }]
  corpusVersion: 0,
  target: null,          // { name, src, canvas, pyr, sat, outW }
  targetVersion: 0,
  units: null, unitsKey: '',
  grains: null, grainsKey: '',
  match: null, matchKey: '',
  order: null,
  maskCanvas: null, maskKey: '',
  running: false,
};
let jobId = 0;

const keyOf = (ids) => JSON.stringify(ids.map((i) => P[i]));
const corpusKey = () => `${S.corpusVersion}|${keyOf(['sliceMode', 'slices', 'scales', 'sliceOverlap', 'augment', 'maxUnits', 'shape', 'softness'])}`;
const grainsKey = () => `${S.targetVersion}|${keyOf(['outW', 'layout', 'size', 'minSize', 'detail', 'overlap', 'jitter', 'sizeVar', 'rotJitter', 'align', 'shape', 'softness', 'seed'])}`;
const matchKey = () => `${corpusKey()}|${grainsKey()}|${keyOf(['k', 'temperature', 'repeat', 'radius', ...GROUPS.map((g) => `w_${g.id}`)])}`;

// ---------------------------------------------------------- status / ctl ---
const setStatus = (t) => { $('#status').textContent = t; };
const setBar = (f) => { $('#bar').style.width = `${Math.round(Math.max(0, Math.min(1, f)) * 100)}%`; };
const yieldNow = () => new Promise((r) => setTimeout(r, 0));

function makeCtl(job, label) {
  return {
    label,
    async tick(f) {
      if (job !== jobId) throw new Cancelled();
      setBar(f); setStatus(`${label} ${Math.round(f * 100)}%`);
      await yieldNow();
      if (job !== jobId) throw new Cancelled();
    },
  };
}

// ------------------------------------------------------------- loading ---
function fitCanvas(src, maxSide) {
  const w = src.width, h = src.height, s = Math.min(1, maxSide / Math.max(w, h));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(w * s)); c.height = Math.max(1, Math.round(h * s));
  const x = c.getContext('2d', { willReadFrequently: true });
  x.imageSmoothingQuality = 'high';
  x.drawImage(src, 0, 0, c.width, c.height);
  return c;
}

// ---- HEIC / HEIF ----------------------------------------------------------
// Safari decodes HEIC natively. Other browsers can't, so the first time a HEIC
// file turns up we lazy-load heic-to (libheif compiled to WebAssembly, ~2.8 MB)
// from a CDN. Nobody pays that cost unless they actually use HEIC.
const HEIC_LIB = 'https://cdn.jsdelivr.net/npm/heic-to@1.6.7/dist/iife/heic-to.js';
const isHeicFile = (f) => /\.(heic|heif)$/i.test(f.name) || /^image\/hei[cf]/i.test(f.type);
let heicLib = null;

function loadHeicLib() {
  if (!heicLib) {
    heicLib = new Promise((res, rej) => {
      setStatus('Loading HEIC decoder…');
      const s = document.createElement('script');
      s.src = HEIC_LIB;
      s.async = true;
      s.onload = () => {
        const g = window.HeicTo;
        const fn = typeof g === 'function' ? g : g?.heicTo;
        fn ? res(fn) : rej(new Error('HEIC decoder loaded but its API was not found'));
      };
      s.onerror = () => rej(new Error('Could not load the HEIC decoder (are you offline?)'));
      document.head.appendChild(s);
    });
    heicLib.catch(() => { heicLib = null; }); // allow a retry later
  }
  return heicLib;
}

async function decodeHeic(file) {
  const heicTo = await loadHeicLib();
  try {
    return await heicTo({ blob: file, type: 'bitmap' });
  } catch {
    // older builds without bitmap output: go via JPEG
    const jpg = await heicTo({ blob: file, type: 'image/jpeg', quality: 0.92 });
    return createImageBitmap(jpg);
  }
}

async function decode(file) {
  try { return await createImageBitmap(file); } catch { /* fall through */ }
  if (isHeicFile(file)) return decodeHeic(file);
  return new Promise((res, rej) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => { URL.revokeObjectURL(url); res(img); };
    img.onerror = (e) => { URL.revokeObjectURL(url); rej(e); };
    img.src = url;
  });
}

async function addCorpusFiles(files) {
  const list = [...files].filter((f) => f.type.startsWith('image/') || isHeicFile(f));
  let n = 0, failed = 0;
  for (const f of list) {
    try {
      const bmp = await decode(f);
      addCorpusCanvas(f.name, fitCanvas(bmp, +P.corpusRes));
      bmp.close?.();
    } catch (e) { failed++; console.warn('Could not read', f.name, e); }
    n++;
    setBar(n / list.length); setStatus(`Loading corpus ${n}/${list.length}`);
    if (n % 4 === 0) await yieldNow();
  }
  corpusChanged();
  if (failed) setStatus(`${S.corpus.length} corpus images loaded · ${failed} file${failed > 1 ? 's' : ''} could not be read.`);
}

function addCorpusCanvas(name, canvas) {
  S.corpus.push({ name, canvas, pyr: buildPyramid(canvas) });
}

function corpusChanged() {
  S.corpusVersion++;
  renderThumbs();
  setStatus(`${S.corpus.length} corpus images loaded.`);
  setBar(0);
  markDirty();
}

function renderThumbs() {
  const box = $('#corpus-thumbs');
  box.innerHTML = '';
  const MAX = 31;
  S.corpus.slice(0, S.corpus.length > MAX + 1 ? MAX : MAX + 1).forEach((c) => {
    const t = document.createElement('canvas');
    t.width = t.height = 48; t.title = c.name;
    const x = t.getContext('2d');
    const s = Math.min(c.canvas.width, c.canvas.height);
    x.drawImage(c.canvas, (c.canvas.width - s) / 2, (c.canvas.height - s) / 2, s, s, 0, 0, 48, 48);
    box.appendChild(t);
  });
  if (S.corpus.length > MAX + 1) {
    const m = document.createElement('div');
    m.className = 'more'; m.textContent = `+${S.corpus.length - MAX}`;
    box.appendChild(m);
  }
  $('#corpus-count').textContent = S.corpus.length ? `${S.corpus.length} images` : '';
}

async function setTargetFile(file) {
  setStatus(`Loading ${file.name}…`);
  const bmp = await decode(file);
  setTarget(file.name, fitCanvas(bmp, 2400));
  bmp.close?.();
}

function setTarget(name, canvas) {
  S.target = { name, src: canvas, canvas: null, outW: 0 };
  S.targetVersion++;
  const th = $('#target-thumb');
  th.hidden = false;
  th.width = 300; th.height = Math.round((300 * canvas.height) / canvas.width);
  th.getContext('2d').drawImage(canvas, 0, 0, th.width, th.height);
  prepareTarget();
  const tv = $('#target-view');
  tv.width = canvas.width; tv.height = canvas.height;
  tv.getContext('2d').drawImage(canvas, 0, 0);
  markDirty();
}

function prepareTarget() {
  const T = S.target;
  if (!T || T.outW === P.outW) return;
  const W = +P.outW, H = Math.max(1, Math.round((W * T.src.height) / T.src.width));
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const x = c.getContext('2d', { willReadFrequently: true });
  x.imageSmoothingQuality = 'high';
  x.drawImage(T.src, 0, 0, W, H);
  T.canvas = c; T.pyr = buildPyramid(c); T.sat = buildSAT(T.pyr[0]); T.outW = P.outW;
}

// ------------------------------------------------------------- pipeline ---
const AUG = { none: [0], mirror: [0, 4], rot: [0, 1, 2, 3], all: [0, 1, 2, 3, 4, 5, 6, 7] };

function buildUnitList() {
  const crops = [];
  S.corpus.forEach((c, idx) => {
    const w = c.canvas.width, h = c.canvas.height, short = Math.min(w, h);
    if (P.sliceMode === 'whole') {
      crops.push([idx, (w - short) / 2, (h - short) / 2, short]);
      return;
    }
    for (let lvl = 0; lvl < P.scales; lvl++) {
      const n = P.slices * (1 << lvl);
      const side = short / n;
      if (side < 4) break;
      const hop = Math.max(1, side * (1 - P.sliceOverlap));
      for (let y = 0; y + side <= h + 0.01; y += hop)
        for (let x = 0; x + side <= w + 0.01; x += hop) crops.push([idx, x, y, side]);
    }
  });
  const all = [];
  for (const c of crops) for (const t of AUG[P.augment]) all.push([...c, t]);
  if (all.length > P.maxUnits) shuffle(all, makeRng(1234)).length = P.maxUnits;
  return all;
}

async function analyseCorpus(ctl) {
  const list = buildUnitList();
  const N = list.length;
  const U = {
    N, img: new Int32Array(N), sx: new Float32Array(N), sy: new Float32Array(N),
    side: new Float32Array(N), t: new Uint8Array(N),
    feat: new Float32Array(N * D), rgb: new Float32Array(N * 3),
  };
  const mask = buildMask(P.shape, P.softness, A);
  const buf = new Float32Array(A * A * 3);
  let t0 = performance.now();
  for (let u = 0; u < N; u++) {
    const [img, sx, sy, side, t] = list[u];
    U.img[u] = img; U.sx[u] = sx; U.sy[u] = sy; U.side[u] = side; U.t[u] = t;
    sampleWindow(S.corpus[img].pyr, sx + side / 2, sy + side / 2, unitMatrix(side, t), buf);
    computeFeatures(buf, mask, U.feat, u * D, U.rgb, u * 3);
    if ((u & 63) === 0 && performance.now() - t0 > 30) { await ctl.tick(u / N); t0 = performance.now(); }
  }
  return U;
}

async function analyseGrains(ctl) {
  prepareTarget();
  const T = S.target, W = T.canvas.width, H = T.canvas.height;
  const rng = makeRng(+P.seed);
  const g = makeGrains(P, W, H, rng, T.sat);
  g.feat = new Float32Array(g.G * D);
  g.rgb = new Float32Array(g.G * 3);
  const mask = buildMask(P.shape, P.softness, A);
  const ones = new Float32Array(A * A).fill(1);
  const buf = new Float32Array(A * A * 3);
  const align = P.align === 'on';
  let t0 = performance.now();
  for (let i = 0; i < g.G; i++) {
    if (align) {
      // Estimate the local gradient direction with an unrotated, unmasked window,
      // then turn the grain so its long axis follows the edge.
      sampleWindow(T.pyr, g.x[i], g.y[i], grainMatrix(g.size[i], 0), buf);
      computeFeatures(buf, ones, g.feat, i * D, g.rgb, i * 3);
      const c = g.feat[i * D + 5], s = g.feat[i * D + 6];
      if (Math.hypot(c, s) > 0.08) g.angle[i] += Math.atan2(s, c) / 2 + Math.PI / 2;
    }
    sampleWindow(T.pyr, g.x[i], g.y[i], grainMatrix(g.size[i], g.angle[i]), buf);
    computeFeatures(buf, mask, g.feat, i * D, g.rgb, i * 3);
    if ((i & 63) === 0 && performance.now() - t0 > 30) { await ctl.tick(i / g.G); t0 = performance.now(); }
  }
  return g;
}

async function runMatch(ctl) {
  const weights = Object.fromEntries(GROUPS.map((g) => [g.id, P[`w_${g.id}`]]));
  const sc = buildScaling(S.units.feat, S.units.N, weights);
  if (!sc.Da) throw new Error('All descriptor weights are zero — raise at least one.');
  const uF = project(S.units.feat, S.units.N, sc);
  const gF = project(S.grains.feat, S.grains.G, sc);
  return match(gF, S.grains.G, uF, S.units.N, sc.Da, {
    k: P.k, temperature: P.temperature, repeat: P.repeat, radius: P.radius,
    rng: makeRng(+P.seed + 101), gx: S.grains.x, gy: S.grains.y, gs: S.grains.size, ref: sc.ref,
  }, ctl);
}

async function renderOutput(ctl) {
  const mk = `${P.shape}|${P.softness}`;
  if (S.maskKey !== mk) { S.maskCanvas = makeMaskCanvas(P.shape, P.softness); S.maskKey = mk; }
  S.order = renderOrder(P.order, S.grains, S.match, makeRng(+P.seed + 202));
  const out = $('#out');
  out.width = S.target.canvas.width; out.height = S.target.canvas.height;
  const ghost = $('#ghost');
  ghost.width = out.width; ghost.height = out.height;
  ghost.getContext('2d').drawImage(S.target.canvas, 0, 0);
  $('#empty').hidden = true;
  await renderMosaic(out.getContext('2d'), S, P, 1, S.order, ctl);
  $('#export').disabled = false;
}

const times = {};
async function run() {
  if (S.running) { jobId++; return; }           // second press cancels
  if (!S.corpus.length) { setStatus('Add some corpus images first (or Load demo).'); return; }
  if (!S.target) { setStatus('Choose a target image first.'); return; }
  const job = ++jobId;
  S.running = true; updateRunButton();
  try {
    let t = performance.now();
    if (S.unitsKey !== corpusKey()) {
      S.units = await analyseCorpus(makeCtl(job, 'Analysing corpus'));
      S.unitsKey = corpusKey(); S.match = null;
      times.corpus = performance.now() - t;
    }
    t = performance.now();
    if (S.grainsKey !== grainsKey()) {
      S.grains = await analyseGrains(makeCtl(job, 'Analysing target'));
      S.grainsKey = grainsKey(); S.match = null;
      times.grains = performance.now() - t;
    }
    t = performance.now();
    if (!S.match || S.matchKey !== matchKey()) {
      S.match = await runMatch(makeCtl(job, 'Matching'));
      S.matchKey = matchKey();
      times.match = performance.now() - t;
    }
    t = performance.now();
    await renderOutput(makeCtl(job, 'Rendering'));
    times.render = performance.now() - t;
    setBar(1); setStatus('Done.');
    updateStats();
    if (currentView === 'space') refreshSpace();
  } catch (e) {
    if (e instanceof Cancelled) setStatus('Cancelled.');
    else { console.error(e); setStatus(`Error: ${e.message}`); }
  } finally {
    S.running = false; updateRunButton(); markDirty();
    setTimeout(() => { if (!S.running) setBar(0); }, 600);
    if (pendingRun) { pendingRun = false; setTimeout(run, 0); }
    else if (pendingRender) { pendingRender = false; rerender(); }
  }
}

let pendingRender = false, pendingRun = false;
let renderTimer = 0;
function rerender() {
  if (!S.match) return;
  if (S.running) { pendingRender = true; return; }
  clearTimeout(renderTimer);
  renderTimer = setTimeout(async () => {
    const job = ++jobId;
    S.running = true; updateRunButton();
    try {
      const t = performance.now();
      await renderOutput(makeCtl(job, 'Rendering'));
      times.render = performance.now() - t;
      setStatus('Done.'); updateStats();
    } catch (e) { if (!(e instanceof Cancelled)) { console.error(e); setStatus(`Error: ${e.message}`); } }
    finally {
      S.running = false; updateRunButton(); setTimeout(() => !S.running && setBar(0), 400);
      if (pendingRun) { pendingRun = false; setTimeout(run, 0); }
    }
  }, 120);
}

function updateStats() {
  if (!S.match) return;
  const used = S.match.usage.reduce((a, v) => a + (v > 0), 0);
  let md = 0;
  for (let i = 0; i < S.grains.G; i++) md += S.match.dist[i];
  md /= S.grains.G || 1;
  const f = (ms) => (ms == null ? '–' : ms < 1000 ? `${ms | 0}ms` : `${(ms / 1000).toFixed(1)}s`);
  $('#stats').textContent =
    `${S.units.N.toLocaleString()} units · ${S.grains.G.toLocaleString()} grains · ${used.toLocaleString()} distinct used · mean dist ${md.toFixed(2)}` +
    ` · corpus ${f(times.corpus)} target ${f(times.grains)} match ${f(times.match)} render ${f(times.render)}`;
}

function needsRun() {
  return !S.match || S.unitsKey !== corpusKey() || S.grainsKey !== grainsKey() || S.matchKey !== matchKey();
}
function markDirty() {
  $('#run').classList.toggle('dirty', !S.running && needsRun() && S.corpus.length > 0 && !!S.target);
}
function updateRunButton() {
  const b = $('#run');
  b.classList.toggle('running', S.running);
  b.textContent = S.running ? 'Cancel' : 'Synthesise';
  markDirty();
}

// ---------------------------------------------------------------- controls ---
const els = {};
function buildControls() {
  for (const s of SPEC) {
    const host = $(`#ctl-${s.sec}`);
    const row = document.createElement('div');
    row.className = `ctl ${s.cls || ''}`;
    const lab = document.createElement('label');
    lab.textContent = s.label; lab.htmlFor = `p-${s.id}`;
    if (s.hint) lab.title = s.hint;
    row.appendChild(lab);
    let input, out;
    if (s.type === 'range') {
      out = document.createElement('output');
      input = Object.assign(document.createElement('input'), { type: 'range', min: s.min, max: s.max, step: s.step });
      row.append(out, input);
    } else if (s.type === 'number') {
      input = Object.assign(document.createElement('input'), { type: 'number', min: s.min, max: s.max, step: 1 });
      row.appendChild(input);
    } else {
      input = document.createElement('select');
      for (const [v, t] of s.opts) input.add(new Option(t, v));
      row.appendChild(input);
    }
    input.id = `p-${s.id}`;
    input.addEventListener('input', () => onChange(s, input));
    host.appendChild(row);
    els[s.id] = { s, row, input, out };
  }
  syncControls();
}

function syncControls() {
  for (const { s, row, input, out } of Object.values(els)) {
    input.value = P[s.id];
    if (out) out.textContent = s.fmt ? s.fmt(+P[s.id]) : P[s.id];
    row.hidden = s.showIf ? !s.showIf(P) : false;
  }
  els.size.row.querySelector('label').textContent = P.layout === 'quadtree' ? 'Largest grain' : 'Grain size';
}

let liveTimer = 0;
function onChange(s, input) {
  P[s.id] = s.type === 'select' ? input.value : +input.value;
  syncControls();
  $('#preset').value = '';
  if (s.stage === 'load') return;
  if (s.stage === 'render') { rerender(); return; }
  markDirty();
  if ($('#live').checked) {
    clearTimeout(liveTimer);
    liveTimer = setTimeout(() => {
      if (S.running) { jobId++; pendingRun = true; } else run();
    }, 350);
  }
}

// --------------------------------------------------------------- inspector ---
function setupInspector() {
  const out = $('#out'), box = $('#inspector'), ic = $('#insp-canvas'), txt = $('#insp-text');
  out.addEventListener('mousemove', (e) => {
    if (!S.match || !S.order || S.running) return;
    const r = out.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * out.width;
    const y = ((e.clientY - r.top) / r.height) * out.height;
    let hit = -1;
    for (let n = S.order.length - 1; n >= 0; n--) {
      const g = S.order[n], h = S.grains.size[g] / 2;
      if (Math.abs(S.grains.x[g] - x) < h && Math.abs(S.grains.y[g] - y) < h) { hit = g; break; }
    }
    if (hit < 0) { box.hidden = true; return; }
    const u = S.match.chosen[hit], U = S.units;
    const ctx = ic.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, 96, 96);
    ctx.translate(48, 48);
    ctx.rotate((U.t[u] & 3) * Math.PI / 2);
    if (U.t[u] >> 2) ctx.scale(-1, 1);
    ctx.drawImage(S.corpus[U.img[u]].canvas, U.sx[u], U.sy[u], U.side[u], U.side[u], -48, -48, 96, 96);
    const tf = ['', '↻90°', '↻180°', '↻270°', 'mirror', 'mirror ↻90°', 'mirror ↻180°', 'mirror ↻270°'][U.t[u]];
    txt.innerHTML =
      `<b>${escapeHtml(S.corpus[U.img[u]].name)}</b><br>` +
      `crop ${U.side[u] | 0}px @ ${U.sx[u] | 0},${U.sy[u] | 0} ${tf}<br>` +
      `distance ${S.match.dist[hit].toFixed(2)}<br>` +
      `used ${S.match.usage[u]}× in this image`;
    box.hidden = false;
  });
  out.addEventListener('mouseleave', () => { box.hidden = true; });
  const ghost = $('#ghost');
  out.addEventListener('pointerdown', () => S.match && ghost.classList.add('on'));
  window.addEventListener('pointerup', () => ghost.classList.remove('on'));
}

const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// ------------------------------------------------------------------- views ---
let currentView = 'output';
function setupTabs() {
  document.querySelectorAll('.tabs [role=tab]').forEach((b) => b.addEventListener('click', () => {
    currentView = b.dataset.view;
    document.querySelectorAll('.tabs [role=tab]').forEach((x) => x.classList.toggle('active', x === b));
    document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.dataset.view === currentView));
    if (currentView === 'space') refreshSpace();
  }));
  const sx = $('#sp-x'), sy = $('#sp-y');
  for (const d of PLOT_DIMS) { sx.add(new Option(d.name, d.i)); sy.add(new Option(d.name, d.i)); }
  sx.value = '1'; sy.value = '2';
  [sx, sy, $('#sp-grains')].forEach((e) => e.addEventListener('input', refreshSpace));
}

function refreshSpace() {
  const c = $('#space');
  const r = c.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  c.width = Math.max(300, r.width * dpr) | 0; c.height = Math.max(240, r.height * dpr) | 0;
  c.style.width = `${r.width}px`; c.style.height = `${r.height}px`;
  drawScatter(c, S, +$('#sp-x').value, +$('#sp-y').value, $('#sp-grains').checked);
}

// ------------------------------------------------------------------ export ---
async function exportPNG() {
  if (!S.match) return;
  const scale = +$('#export-scale').value;
  let canvas = $('#out');
  if (scale > 1) {
    if (S.running) return;
    const job = ++jobId;
    S.running = true; updateRunButton();
    canvas = document.createElement('canvas');
    canvas.width = S.target.canvas.width * scale; canvas.height = S.target.canvas.height * scale;
    try { await renderMosaic(canvas.getContext('2d'), S, P, scale, S.order, makeCtl(job, `Rendering ${scale}×`)); }
    catch (e) { S.running = false; updateRunButton(); setStatus(e instanceof Cancelled ? 'Cancelled.' : `Error: ${e.message}`); return; }
    S.running = false; updateRunButton(); setBar(0); setStatus('Done.');
  }
  canvas.toBlob((blob) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    const base = (S.target.name || 'target').replace(/\.[^.]+$/, '');
    a.download = `grainfield-${base}-${scale}x.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }, 'image/png');
}

// ------------------------------------------------------------------- wiring ---
function setupDrop(zone, input, handler) {
  input.addEventListener('change', () => { if (input.files.length) handler(input.files); input.value = ''; });
  zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('over'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault(); zone.classList.remove('over');
    if (e.dataTransfer.files.length) handler(e.dataTransfer.files);
  });
}

function init() {
  buildControls();
  setupTabs();
  setupInspector();

  const pre = $('#preset');
  for (const name of Object.keys(PRESETS)) pre.add(new Option(name, name));
  pre.addEventListener('input', () => {
    if (!pre.value) return;
    const keepSeed = P.seed, keepW = P.outW, keepRes = P.corpusRes;
    Object.assign(P, DEFAULTS, PRESETS[pre.value], { seed: keepSeed, outW: keepW, corpusRes: keepRes });
    const v = pre.value;
    syncControls(); pre.value = v;
    if (S.corpus.length && S.target) run(); else markDirty();
  });

  setupDrop($('#corpus-drop'), $('#corpus-input'), addCorpusFiles);
  setupDrop($('#target-drop'), $('#target-input'), (files) => setTargetFile(files[0]).then(() => setStatus('Target loaded.')).catch((e) => setStatus(`Could not read that image${e?.message ? ` — ${e.message}` : ''}.`)));

  $('#corpus-clear').addEventListener('click', () => {
    S.corpus = []; S.units = null; S.unitsKey = ''; S.match = null; corpusChanged();
  });
  $('#corpus-add-target').addEventListener('click', () => {
    if (!S.target) { setStatus('No target loaded.'); return; }
    addCorpusCanvas(`${S.target.name} (target)`, fitCanvas(S.target.src, +P.corpusRes));
    corpusChanged();
  });
  $('#demo').addEventListener('click', () => {
    S.corpus = [];
    for (const d of demoCorpus()) addCorpusCanvas(d.name, d.canvas);
    corpusChanged();
    const t = demoTarget();
    setTarget(t.name, t.canvas);
    run();
  });
  $('#run').addEventListener('click', run);
  $('#export').addEventListener('click', exportPNG);
  window.addEventListener('resize', () => currentView === 'space' && refreshSpace());
  window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); run(); }
  });

  // Debug/automation hook
  window.grainfield = { S, P, run, syncControls };
}

init();
