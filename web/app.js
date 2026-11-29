/* Project page logic.
 *
 * 1. Fills every number on the page from data.json (generated from the repository's result files,
 *    never typed by hand) and draws the per-class bar chart.
 * 2. Runs the two YOLO models in the browser with ONNX Runtime Web (WebAssembly):
 *      picture -> letterbox to 640x640 -> model -> decode boxes -> non-max suppression -> draw.
 *    The decode/NMS steps below mirror what Ultralytics does after the network in Python.
 */
'use strict';

const MODELS = { base: 'models/baseline_coco.onnx', fine: 'models/finetuned_idd.onnx' };
const SIZE = 640;                 // fixed network input size (the ONNX files were exported at 640x640)
const MIN_CONF = 0.05;            // detections below this are never kept; the slider filters above it
const IOU_THR = 0.7;              // NMS overlap threshold (Ultralytics' predict default)
const MAX_DET = 300;
const MAX_SIDE = 1280;            // large uploads are shrunk to this long side before inference
const PALETTE = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#46a6a6', '#f032e6', '#9a6324',
                 '#800000', '#808000', '#000075', '#e6a800', '#008080', '#a0a0a0', '#ff6f91'];

const $ = (id) => document.getElementById(id);
const state = { data: null, names: null, sessions: null, samples: [], dets: { base: [], fine: [] },
                src: null, token: 0 };

/* ---------------------------------------------------------------- page data */

const getPath = (obj, path) => path.split('.').reduce((o, k) => (o == null ? o : o[k]), obj);

function fmt(value, kind) {
  if (typeof value !== 'number') return String(value);
  if (kind === 'pct') return Math.round(value * 100) + '%';
  if (kind) return value.toFixed(Number(kind));
  return value.toLocaleString('en-US');
}

function fillNumbers(data) {
  document.querySelectorAll('[data-fill]').forEach((el) => {
    const v = getPath(data, el.dataset.fill);
    if (v != null) el.textContent = fmt(v, el.dataset.fmt);
  });
}

function renderBars(data) {
  const groups = [
    ['common', 'Common classes (COCO can name them)'],
    ['ambiguous', 'Ambiguous (only a partial COCO match, so not scored)'],
    ['india_specific', 'India-specific (COCO has no such class)'],
  ];
  const MAX = 0.5;                                    // bar width scale: 0.5 AP = full width
  const root = $('bars');
  root.textContent = '';
  for (const [key, title] of groups) {
    const rows = data.per_class.filter((r) => r.group === key);
    const g = document.createElement('div');
    g.className = 'grp';
    g.innerHTML = `<div class="grp-title">${title}</div>`;
    for (const r of rows) {
      const bar = (cls, v, label) => `<div class="bar ${cls}${v == null ? ' na' : ''}">` +
        `<i style="width:${v == null ? 0 : Math.max(0.4, (v / MAX) * 100)}%"></i><span>${label}</span></div>`;
      const row = document.createElement('div');
      row.className = 'row';
      row.innerHTML = `<div class="name">${r.class}</div><div class="bar-pair">` +
        bar('base', r.baseline_ap50_95, r.baseline_ap50_95 == null
          ? (key === 'ambiguous' ? 'not scored (only a partial COCO match)' : 'N/A (COCO has no such class)')
          : r.baseline_ap50_95.toFixed(3)) +
        bar('fine', r.finetuned_ap50_95, r.finetuned_ap50_95.toFixed(3)) + '</div>';
      g.appendChild(row);
    }
    root.appendChild(g);
  }

  // Takeaway sentences are built from the data, so they cannot drift from the chart above.
  const comparable = data.per_class.filter((r) => r.baseline_ap50_95 != null && r.finetuned_ap50_95 > 0);
  const top = [...comparable].sort((a, b) => b.delta - a.delta).slice(0, 4).map((r) => r.class).join(', ');
  const worse = comparable.filter((r) => r.delta < 0).length;
  const h = data.headline;
  const li = [
    `On the ${h.n_classes} common classes the stock model can name, mean AP50-95 rose from <b>${h.base_mean.toFixed(3)}</b> to ` +
      `<b>${h.fine_mean.toFixed(3)}</b> (+${(h.fine_mean - h.base_mean).toFixed(3)}, ${Math.round((h.fine_mean / h.base_mean - 1) * 100)}% relative).`,
    `Largest gains: ${top}. ${worse === 0 ? 'No class got worse.' : worse + ' class(es) got worse.'}`,
    `The autorickshaw reached <b>${h.rickshaw.toFixed(3)}</b> after fine-tuning. The baseline has no score for it because COCO has no such class.`,
    `${Math.round(h.no_coco_share * 100)}% of the validation boxes belong to classes with no direct COCO match, which is why a plain COCO detector falls short on Indian roads.`,
  ];
  $('takeaways').innerHTML = li.map((t) => `<li>${t}</li>`).join('');

  const q = data.qualitative;
  $('smallObjects').textContent =
    `Among the 8 worst images, ${q.failure_small} had a median object smaller than 0.1% of the picture, against ${q.random_small} of 8 random images. ` +
    `Distant and crowded scenes are still missed.`;
}

/* ------------------------------------------------------------ image helpers */

async function toBitmap(blob) {
  try { return await createImageBitmap(blob, { imageOrientation: 'from-image' }); }
  catch (e) {                                          // older browsers: fall back to an <img>
    const url = URL.createObjectURL(blob);
    const img = await new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = url; });
    URL.revokeObjectURL(url);
    return img;
  }
}

/** Draw the picture on a canvas, shrunk so its long side is at most MAX_SIDE. */
function toSourceCanvas(bitmap) {
  const w0 = bitmap.width, h0 = bitmap.height;
  const k = Math.min(1, MAX_SIDE / Math.max(w0, h0));
  const c = document.createElement('canvas');
  c.width = Math.round(w0 * k);
  c.height = Math.round(h0 * k);
  c.getContext('2d').drawImage(bitmap, 0, 0, c.width, c.height);
  return c;
}

/** Letterbox: scale to fit 640x640 keeping the aspect ratio, pad with grey (114), return CHW floats in 0..1. */
function preprocess(canvas) {
  const w = canvas.width, h = canvas.height;
  const r = Math.min(SIZE / w, SIZE / h);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const dx = Math.floor((SIZE - nw) / 2), dy = Math.floor((SIZE - nh) / 2);
  const lb = document.createElement('canvas');
  lb.width = lb.height = SIZE;
  const ctx = lb.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = 'rgb(114,114,114)';
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.drawImage(canvas, dx, dy, nw, nh);
  const px = ctx.getImageData(0, 0, SIZE, SIZE).data;       // RGBA bytes
  const plane = SIZE * SIZE;
  const out = new Float32Array(3 * plane);
  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    out[i] = px[p] / 255;                 // R plane
    out[plane + i] = px[p + 1] / 255;     // G plane
    out[2 * plane + i] = px[p + 2] / 255; // B plane
  }
  return { input: out, r, dx, dy, w, h };
}

/* ------------------------------------------------------------ post-processing */

function iouOf(a, b) {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

/** Greedy non-max suppression, per class: keep the best box, drop same-class boxes that overlap it too much. */
function nms(boxes) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of boxes) {
    if (keep.length >= MAX_DET) break;
    if (!keep.some((k) => k.cls === b.cls && iouOf(k, b) > IOU_THR)) keep.push(b);
  }
  return keep;
}

/**
 * The YOLO11 output has shape [1, 4 + classes, 8400]: for each of the 8400 candidate boxes, four numbers
 * (centre x, centre y, width, height, in 640-px letterbox coordinates) then one score per class.
 */
function decode(data, dims, meta) {
  const nc = dims[1] - 4, n = dims[2];
  const boxes = [];
  for (let i = 0; i < n; i++) {
    let best = -1, score = 0;
    for (let c = 0; c < nc; c++) {
      const s = data[(4 + c) * n + i];
      if (s > score) { score = s; best = c; }
    }
    if (score < MIN_CONF) continue;
    const cx = data[i], cy = data[n + i], bw = data[2 * n + i], bh = data[3 * n + i];
    // undo the letterbox: remove the padding, divide by the scale, clip to the picture
    const x1 = Math.max(0, (cx - bw / 2 - meta.dx) / meta.r);
    const y1 = Math.max(0, (cy - bh / 2 - meta.dy) / meta.r);
    const x2 = Math.min(meta.w, (cx + bw / 2 - meta.dx) / meta.r);
    const y2 = Math.min(meta.h, (cy + bh / 2 - meta.dy) / meta.r);
    if (x2 > x1 && y2 > y1) boxes.push({ x1, y1, x2, y2, score, cls: best });
  }
  return nms(boxes);
}

async function detect(session, meta) {
  const input = new ort.Tensor('float32', meta.input, [1, 3, SIZE, SIZE]);
  const res = await session.run({ [session.inputNames[0]]: input });
  const out = res[session.outputNames[0]];
  return decode(out.data, out.dims, meta);
}

/* ------------------------------------------------------------------ drawing */

function draw(canvas, source, dets, names, thr) {
  canvas.width = source.width;
  canvas.height = source.height;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(source, 0, 0);
  const lw = Math.max(2, Math.round(Math.max(source.width, source.height) / 400));
  const fs = Math.max(11, Math.round(Math.max(source.width, source.height) / 60));
  ctx.lineWidth = lw;
  ctx.font = `600 ${fs}px system-ui, sans-serif`;
  ctx.textBaseline = 'top';
  const shown = dets.filter((d) => d.score >= thr);
  for (const d of shown) {
    const color = PALETTE[d.cls % PALETTE.length];
    ctx.strokeStyle = color;
    ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);
    const label = `${names[d.cls]} ${d.score.toFixed(2)}`;
    const tw = ctx.measureText(label).width + 6;
    const ty = d.y1 - fs - 3 >= 0 ? d.y1 - fs - 3 : d.y1;     // keep the label inside the picture
    ctx.fillStyle = color;
    ctx.fillRect(d.x1, ty, tw, fs + 3);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, d.x1 + 3, ty + 1);
  }
  return shown;
}

function chips(el, shown, names) {
  const counts = new Map();
  shown.forEach((d) => counts.set(names[d.cls], (counts.get(names[d.cls]) || 0) + 1));
  if (!counts.size) { el.innerHTML = '<span class="chip none">nothing detected</span>'; return; }
  el.innerHTML = [...counts.entries()].sort((a, b) => b[1] - a[1])
    .map(([n, k]) => `<span class="chip${n === 'autorickshaw' ? ' hot' : ''}"><b>${k}</b> ${n}</span>`).join('');
}

function render() {
  if (!state.src || !state.names) return;
  const thr = Number($('conf').value);
  $('confOut').textContent = thr.toFixed(2);
  chips($('chipsBase'), draw($('cBase'), state.src, state.dets.base, state.names.coco, thr), state.names.coco);
  chips($('chipsFine'), draw($('cFine'), state.src, state.dets.fine, state.names.idd, thr), state.names.idd);
}

/* --------------------------------------------------------------------- flow */

function setStatus(text, isError) {
  const s = $('status');
  s.textContent = text;
  s.classList.toggle('error', !!isError);
}

async function run(bitmap) {
  const token = ++state.token;                  // a newer click cancels the display of an older run
  state.src = toSourceCanvas(bitmap);
  state.dets = { base: [], fine: [] };
  render();                                      // show the picture straight away, boxes follow
  if (!state.sessions) { setStatus('Loading the models (about 21 MB, first visit only)…'); return; }
  setStatus('Running both models…');
  await new Promise((r) => setTimeout(r, 30));  // let the browser paint before the heavy work
  const meta = preprocess(state.src);
  const t0 = performance.now();
  const base = await detect(state.sessions.base, meta);
  const t1 = performance.now();
  await new Promise((r) => setTimeout(r, 0));
  const fine = await detect(state.sessions.fine, meta);
  const t2 = performance.now();
  if (token !== state.token) return;
  state.dets = { base, fine };
  render();
  setStatus(`Done. COCO baseline ${((t1 - t0) / 1000).toFixed(1)} s, fine-tuned ${((t2 - t1) / 1000).toFixed(1)} s (in your browser, no server).`);
}

async function loadSample(entry, button) {
  document.querySelectorAll('.sample').forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
  const blob = await (await fetch('assets/samples/' + entry.file)).blob();
  await run(await toBitmap(blob));
}

function buildSamples(list) {
  const label = { autorickshaw: 'Autorickshaws', animal: 'Animal on road', truck: 'Truck', 'most crowded': 'Very crowded', random: 'Random pick' };
  const wrap = $('samples');
  list.forEach((e, i) => {
    const b = document.createElement('button');
    b.className = 'sample';
    b.type = 'button';
    b.setAttribute('aria-pressed', 'false');
    b.innerHTML = `<img src="assets/samples/${e.file}" alt="" loading="lazy"><span>${label[e.why_chosen] || e.why_chosen} (${e.boxes})</span>`;
    b.title = `${e.boxes} labelled objects: ${e.classes.join(', ')}`;
    b.addEventListener('click', () => loadSample(e, b));
    wrap.appendChild(b);
  });
}

async function loadModels() {
  try {
    ort.env.wasm.numThreads = 1;                 // static hosting cannot send the headers multi-threading needs
    const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    const [base, fine] = await Promise.all([ort.InferenceSession.create(MODELS.base, opt),
                                            ort.InferenceSession.create(MODELS.fine, opt)]);
    state.sessions = { base, fine };
    return true;
  } catch (err) {
    console.error(err);
    setStatus('The live demo could not start in this browser. The results below and the code on GitHub still work.', true);
    return false;
  }
}

async function main() {
  const [data, names, samples] = await Promise.all([
    fetch('data.json').then((r) => r.json()),
    fetch('models/classes.json').then((r) => r.json()),
    fetch('assets/samples/index.json').then((r) => r.json()),
  ]);
  state.data = data; state.names = names; state.samples = samples;
  fillNumbers(data);
  renderBars(data);
  buildSamples(samples);

  const first = document.querySelector('.sample');
  if (first) await loadSample(samples[0], first);      // picture visible while the models load

  $('conf').addEventListener('input', render);
  $('file').addEventListener('change', async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    document.querySelectorAll('.sample').forEach((b) => b.setAttribute('aria-pressed', 'false'));
    try { await run(await toBitmap(f)); }
    catch (err) { setStatus('That file could not be read as a picture.', true); }
    e.target.value = '';
  });

  if (typeof ort === 'undefined') {
    setStatus('The live demo could not start (the model runtime did not load). The results below still work.', true);
    return;
  }
  if (await loadModels() && first) await loadSample(samples[0], first);
}

main().catch((err) => { console.error(err); setStatus('Something went wrong while loading the page.', true); });
