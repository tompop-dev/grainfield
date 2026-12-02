// Procedural demo material so the app can be tried without uploading anything.
import { makeRng } from './layout.js';

const hsl = (h, s, l) => `hsl(${h % 360}, ${s}%, ${l}%)`;

export function demoCorpus(count = 90, seed = 7) {
  const rng = makeRng(seed);
  const out = [];
  for (let n = 0; n < count; n++) {
    const c = document.createElement('canvas');
    c.width = c.height = 256;
    const x = c.getContext('2d', { willReadFrequently: true });
    const h = rng() * 360, h2 = h + 40 + rng() * 180;
    const s = 30 + rng() * 60, l = 15 + rng() * 70;
    const kind = n % 6;
    x.fillStyle = hsl(h, s, l); x.fillRect(0, 0, 256, 256);
    x.save(); x.translate(128, 128); x.rotate(rng() * Math.PI);
    if (kind === 0) {               // gradient
      const g = x.createLinearGradient(-181, 0, 181, 0);
      g.addColorStop(0, hsl(h, s, l)); g.addColorStop(1, hsl(h2, s, 100 - l));
      x.fillStyle = g; x.fillRect(-181, -181, 362, 362);
    } else if (kind === 1) {        // stripes
      const f = 6 + rng() * 40;
      x.fillStyle = hsl(h2, s, 100 - l);
      for (let i = -200; i < 200; i += f) x.fillRect(i, -200, f * (0.2 + rng() * 0.5), 400);
    } else if (kind === 2) {        // rings
      x.lineWidth = 4 + rng() * 14; x.strokeStyle = hsl(h2, s, 100 - l);
      for (let r = 10; r < 190; r += x.lineWidth * 2.2) { x.beginPath(); x.arc(0, 0, r, 0, 7); x.stroke(); }
    } else if (kind === 3) {        // blobs
      for (let i = 0; i < 14; i++) {
        x.fillStyle = hsl(h + rng() * 90, s, 20 + rng() * 70);
        x.beginPath(); x.arc(rng() * 300 - 150, rng() * 300 - 150, 8 + rng() * 50, 0, 7); x.fill();
      }
    } else if (kind === 4) {        // half split
      x.fillStyle = hsl(h2, s, 100 - l); x.fillRect(-200, rng() * 120 - 60, 400, 400);
    } else {                        // checks
      const f = 16 + rng() * 48; x.fillStyle = hsl(h2, s * 0.6, 100 - l);
      for (let i = -6; i < 6; i++) for (let j = -6; j < 6; j++) if ((i + j) & 1) x.fillRect(i * f, j * f, f, f);
    }
    x.restore();
    // a little grain so textures are not perfectly flat
    const id = x.getImageData(0, 0, 256, 256);
    for (let p = 0; p < id.data.length; p += 4) {
      const v = (rng() - 0.5) * 18;
      id.data[p] += v; id.data[p + 1] += v; id.data[p + 2] += v;
    }
    x.putImageData(id, 0, 0);
    out.push({ name: `demo-${String(n).padStart(2, '0')}`, canvas: c });
  }
  return out;
}

export function demoTarget() {
  const W = 960, H = 640;
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const x = c.getContext('2d');
  const sky = x.createLinearGradient(0, 0, 0, H * 0.62);
  sky.addColorStop(0, '#1b1f4a'); sky.addColorStop(0.55, '#c2477a'); sky.addColorStop(1, '#ffb15c');
  x.fillStyle = sky; x.fillRect(0, 0, W, H);
  const sun = x.createRadialGradient(W * 0.62, H * 0.5, 10, W * 0.62, H * 0.5, 120);
  sun.addColorStop(0, '#fff6d0'); sun.addColorStop(0.5, '#ffd27a'); sun.addColorStop(1, 'rgba(255,170,80,0)');
  x.fillStyle = sun; x.beginPath(); x.arc(W * 0.62, H * 0.5, 120, 0, 7); x.fill();
  const ridge = (base, amp, col, seed) => {
    const r = makeRng(seed);
    x.fillStyle = col; x.beginPath(); x.moveTo(0, H);
    let y = base;
    for (let px = 0; px <= W; px += 16) { y += (r() - 0.5) * amp; y = Math.min(H, Math.max(base - amp * 3, y)); x.lineTo(px, y); }
    x.lineTo(W, H); x.fill();
  };
  ridge(H * 0.55, 30, '#5a2a5e', 3);
  ridge(H * 0.62, 24, '#2e1a40', 9);
  x.fillStyle = '#0d1a2b'; x.fillRect(0, H * 0.7, W, H * 0.3);
  for (let i = 0; i < 40; i++) {
    const yy = H * 0.7 + i * 5 + Math.random() * 3;
    x.fillStyle = `rgba(255,190,110,${0.5 - i * 0.012})`;
    x.fillRect(W * 0.62 - 90 + Math.sin(i) * 20, yy, 180 - i * 3, 2);
  }
  x.fillStyle = '#05070d';
  x.beginPath(); x.moveTo(W * 0.08, H); x.lineTo(W * 0.14, H * 0.38); x.lineTo(W * 0.2, H); x.fill();
  return { name: 'demo-sunset', canvas: c };
}
