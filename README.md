# Grainfield

**Concatenative synthesis for images.** You give it a bank of images (the *corpus*) and a *target*. It rebuilds the target out of small grains cut from the corpus. Each grain is picked by a weighted k-nearest-neighbour search over visual descriptors.

The idea is the same as concatenative sound synthesis (CataRT and similar tools). The corpus is cut into units, each unit is described, and the target is rebuilt by picking the unit nearest to each piece of the target.

Accepts JPEG, PNG, WebP, GIF, AVIF and **HEIC/HEIF** (iPhone photos). Safari decodes HEIC natively. In other browsers a WebAssembly decoder ([heic-to](https://github.com/hoppergee/heic-to)) is loaded from jsDelivr the first time a HEIC file is added, so that one feature needs an internet connection.

Everything runs in the browser. There is no server, no build step and there are no dependencies. Images never leave your machine.

## Run it

ES modules don't load over `file://`, so serve the folder:

```bash
cd grainfield
python3 -m http.server 8000
# open http://localhost:8000
```

### Host on GitHub Pages

1. Push this folder to a repo, with the files at the repo root or in `/docs`.
2. Go to **Settings → Pages → Build and deployment → Deploy from a branch**, then choose `main` and the root (or `/docs`).
3. Your site will be at `https://<user>.github.io/<repo>/`.

`.nojekyll` is included so Pages serves the files as they are.

## How it works

```
corpus images ─► units (crops × scales × rotations/mirrors) ─► descriptors ─┐
                                                                            ├─► weighted k-NN ─► compositing
target image ──► grain layout (grid / hex / scatter / quadtree) ─► descriptors ┘
```

**Units.** Each corpus image is either used whole (a classic photomosaic) or sliced into a grid of square crops. Slicing can run at several scale levels, with overlapping slices. You can also add mirrored and rotated copies of each crop. A capped random subsample keeps the matching time bounded.

**Descriptors.** Every unit and every target grain is resampled to a 16×16 window. Sampling uses a box-filtered mip pyramid with 2×2 supersampling, so it's alias-free at any grain size. The window is weighted by the grain-shape mask, so a circular grain is described only by what's inside the circle. Then a 24-dimensional vector is computed in CIELAB:

| Group | Dims | What it captures |
|---|---|---|
| Brightness | 1 | mean L* |
| Colour | 2 | mean a*, b* |
| Contrast | 1 | std-dev of L* |
| Edge energy | 1 | mean gradient magnitude |
| Orientation | 2 | magnitude-weighted doubled-angle gradient vector (direction + coherence) |
| Structure | 9 | 3×3 block L* relative to the mean, i.e. where the light and dark sit |
| Colour layout | 8 | 2×2 block a*/b* relative to the mean |

**Matching.** Each group is normalised by its spread across the corpus and scaled by `sqrt(weight / dims)`. That stops the 9-dimensional structure group from drowning out the 1-dimensional brightness group. Your weight sliders then mean what they say. The search is exact brute force with a partial-distance early exit, which handles tens of thousands of grains × units in a few seconds. Brute force is used instead of a tree because it allows re-ranking candidates with penalties that depend on usage:

- **k / randomness**: picks from the k nearest units using a softmax over distance.
- **Repeat penalty**: adds a cost for each time a unit has already been used.
- **No-repeat radius**: a unit can't reappear within N grain-widths of where it was last used.

Grains are matched in a random order, so the penalties spread evenly across the image.

**Rendering.** Each chosen unit is drawn into a grain-sized buffer, using the same rotation or mirror it was analysed with. It's colour-shifted towards the target region's mean, multiplied by the feathered shape mask (built from signed-distance functions) and composited at the grain's position and angle. Changing a render setting only re-renders. It never re-matches.

## Controls worth knowing

- **Grain size + overlap + edge softness** work like grain length, density and window envelope in granular audio. High overlap with soft edges gives smooth clouds. No overlap with hard edges gives tiles.
- **Adaptive quadtree** splits cells where the target is detailed, so small grains go on edges and large grains on flat areas.
- **Orient to target edges** rotates each grain along the local edge direction. Combined with the *brush stroke* shape, it gives a painterly look.
- **Colour transfer** is the classic photomosaic "cheat". Keep it low to let the corpus's own colours show.
- **Descriptor space** plots every unit in two descriptor dimensions, alongside the target's grains. Where target points sit far from any unit, your corpus can't reach that look. Add images that fill the gap.
- **Hover** over the output to see which corpus image each grain came from. **Hold the mouse button** to compare against the target.
- **Ctrl/⌘ + Enter** synthesises. **Live** mode re-runs on every change, which works well with small corpora.

## Code map

| File | Role |
|---|---|
| `js/features.js` | pyramids, rotated window sampler, shape SDF masks, descriptor computation |
| `js/layout.js` | seeded RNG, grain layouts, summed-area tables for the quadtree |
| `js/knn.js` | per-group normalisation, weighting, penalised k-NN |
| `js/render.js` | compositing, draw order, descriptor scatter plot |
| `js/main.js` | UI spec, staged and cached pipeline, presets, inspector, export |
| `js/demo.js` | procedural demo corpus and target |

To add a descriptor, write it into `computeFeatures`, bump `D` and add a group to `GROUPS`. The UI slider and the normalisation pick it up automatically.

## Ideas for extending it

- **Move analysis and matching into a Web Worker**, or onto WebGPU, for very large corpora.
- **Continuity cost.** Concatenative audio scores how well consecutive units join. The image equivalent penalises seams between neighbouring grains, or prefers units cut from adjacent crops of the same source.
- **Video targets.** Synthesise frame by frame, adding a temporal-stability term so that grains don't flicker.
- **Per-region weights.** Paint a mask that changes the descriptor weights or grain size across the image.
- **Save and load the corpus analysis** (as JSON or IndexedDB) so large banks only need analysing once.
