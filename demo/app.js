// Demo local: foto -> YuNet -> alinhamento por 5 pontos -> Solução B (rede, no navegador) e/ou Solução A
// (clássica, no servidor Python em 127.0.0.1) -> decisão em três saídas.
// A rede roda neste navegador (WebGPU, ou WASM sem GPU). A política de segurança da página (index.html) só
// permite falar com esta mesma origem, então nada sai do computador; o contador de requisições mostra isso.
import * as ort from "./vendor/ort.webgpu.bundle.min.mjs";

ort.env.wasm.wasmPaths = new URL("./vendor/", location.href).href;   // relativo à página, não ao módulo
ort.env.wasm.numThreads = 1;                    // sem cross-origin isolation, threads não estão disponíveis

const $ = (id) => document.getElementById(id);
const ARCFACE = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];
let cfg, yunet, backend, template, classical = null, requestsAtReady = 0;
// Rede neural em duas versões (demo/models/config.json): "original" (B2-dex como saiu do treino, 32 bits) e
// "ajustado" (pesos ajustados pelo Claude Opus sem retreino e guardados em 8 bits, README §7.9).
// A versão escolhida é carregada sob demanda e fica em memória.
const ageModels = {};
let variant = null;
const neural = () => cfg.models[variant];
async function ageModel(v = variant) {
  if (!ageModels[v]) ageModels[v] = session(`./models/${cfg.models[v].file}`);
  return (await ageModels[v])[0];
}
let mode = "B", lastFace = null;
const fmt1 = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const fmt0 = new Intl.NumberFormat("pt-BR", { maximumFractionDigits: 0 });
const fmt2 = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

// ------------------------------------------------------------------ carregamento
async function session(url) {
  for (const ep of ["webgpu", "wasm"]) {
    try {
      const s = await ort.InferenceSession.create(url, { executionProviders: [ep] });
      return [s, ep];
    } catch (e) { console.warn(`${url}: ${ep} indisponível`, e); }
  }
  throw new Error(`não consegui carregar ${url}`);
}

function makeTemplate(size, scale, shiftY) {
  return ARCFACE.map(([x, y]) => [((x - 56) / 112 * scale + 0.5) * size, ((y - 56) / 112 * scale + 0.5 + shiftY) * size]);
}

async function init() {
  try {
    cfg = await (await fetch("./models/config.json")).json();
    template = makeTemplate(cfg.face.size, cfg.face.template_scale, cfg.face.template_shift_y);
    $("status").textContent = "Carregando o detector…";
    [yunet] = await session("./models/yunet.onnx");
    let saved = null;
    try { saved = localStorage.getItem("versao-rede"); } catch { /* modo privado */ }
    variant = saved && saved in cfg.models ? saved : cfg.default;
    $("status").textContent = `Carregando a rede (${neural().model_mb.toFixed(0)} MB)…`;
    ageModels[variant] = session(`./models/${neural().file}`);
    [, backend] = await ageModels[variant];
    const be = backend === "webgpu" ? "WebGPU" : "CPU (WASM)";
    $("backend").textContent = `Rede neural em ${be}`;
    $("where-b").textContent = be;
    try {
      const r = await fetch("./api/classical");
      if (r.ok) classical = await r.json();
    } catch { classical = null; }
    if (!classical) {
      $("where-a").textContent = "só com o servidor Python local (make serve-demo), que não está rodando";
      for (const b of document.querySelectorAll('.seg[data-mode="A"], .seg[data-mode="AB"]')) b.disabled = true;
    }
    requestsAtReady = performance.getEntriesByType("resource").length;
    $("status").textContent = "Pronto.";
    $("status").classList.remove("loading");
    for (const b of document.querySelectorAll("#file, #camera")) b.disabled = false;
    for (const b of document.querySelectorAll(".vchip")) {
      b.textContent = cfg.models[b.dataset.variant].label;
      b.title = cfg.models[b.dataset.variant].description;
      b.setAttribute("aria-checked", String(b.dataset.variant === variant));
    }
    setMode("B");
  } catch (e) {
    $("status").classList.remove("loading");
    $("status").textContent = `Erro ao carregar: ${e.message}. Rode "make web" e "make serve-demo" (README §13.7).`;
  }
}

// ------------------------------------------------------------------ YuNet (igual ao cv2.FaceDetectorYN)
function nms(dets, thr = 0.3) {
  dets.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of dets) {
    if (keep.every((k) => iou(k, d) <= thr)) keep.push(d);
  }
  return keep;
}

function iou(a, b) {
  const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  return inter / (a.w * a.h + b.w * b.h - inter + 1e-9);
}

async function detect(source, w, h) {
  const s = Math.min(1, 320 / Math.max(w, h));                         // mesma redução do FaceAligner
  const sw = Math.round(w * s), sh = Math.round(h * s);
  const pw = Math.floor((sw - 1) / 32) * 32 + 32, ph = Math.floor((sh - 1) / 32) * 32 + 32;
  const small = await createImageBitmap(source, { resizeWidth: sw, resizeHeight: sh, resizeQuality: "high" });
  const cv = new OffscreenCanvas(pw, ph), ctx = cv.getContext("2d");
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, pw, ph);
  ctx.drawImage(small, 0, 0);
  const px = ctx.getImageData(0, 0, pw, ph).data, n = pw * ph, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {                                          // BGR, 0–255, NCHW
    x[i] = px[4 * i + 2]; x[n + i] = px[4 * i + 1]; x[2 * n + i] = px[4 * i];
  }
  const out = await yunet.run({ input: new ort.Tensor("float32", x, [1, 3, ph, pw]) });
  const dets = [];
  for (const st of [8, 16, 32]) {
    const cls = out[`cls_${st}`].data, obj = out[`obj_${st}`].data;
    const bb = out[`bbox_${st}`].data, kp = out[`kps_${st}`].data, cols = pw / st;
    for (let i = 0; i < cls.length; i++) {
      const score = Math.sqrt(Math.min(Math.max(cls[i], 0), 1) * Math.min(Math.max(obj[i], 0), 1));
      if (score < 0.7) continue;
      const r = Math.floor(i / cols), c = i % cols;
      const cx = (c + bb[4 * i]) * st, cy = (r + bb[4 * i + 1]) * st;
      const bw = Math.exp(bb[4 * i + 2]) * st, bh = Math.exp(bb[4 * i + 3]) * st;
      const lm = [];
      for (let k = 0; k < 5; k++) lm.push([(kp[10 * i + 2 * k] + c) * st / s, (kp[10 * i + 2 * k + 1] + r) * st / s]);
      dets.push({ x: (cx - bw / 2) / s, y: (cy - bh / 2) / s, w: bw / s, h: bh / s, lm, score });
    }
  }
  const faces = nms(dets);
  return faces.length ? faces.reduce((a, b) => (a.w * a.h >= b.w * b.h ? a : b)) : null;   // maior rosto
}

// ------------------------------------------------------------------ alinhamento (similaridade, mínimos quadrados)
function similarity(src, dst) {
  const mean = (p) => [p.reduce((a, q) => a + q[0], 0) / p.length, p.reduce((a, q) => a + q[1], 0) / p.length];
  const [msx, msy] = mean(src), [mdx, mdy] = mean(dst);
  let num1 = 0, num2 = 0, den = 0;
  for (let i = 0; i < src.length; i++) {
    const sx = src[i][0] - msx, sy = src[i][1] - msy, dx = dst[i][0] - mdx, dy = dst[i][1] - mdy;
    num1 += sx * dx + sy * dy; num2 += sx * dy - sy * dx; den += sx * sx + sy * sy;
  }
  const a = num1 / den, b = num2 / den;
  return { a, b, tx: mdx - (a * msx - b * msy), ty: mdy - (b * msx + a * msy) };
}

async function align(source, w, h, lm) {
  const size = cfg.face.size;
  const iod = Math.hypot(lm[0][0] - lm[1][0], lm[0][1] - lm[1][1]);
  const iodT = Math.hypot(template[0][0] - template[1][0], template[0][1] - template[1][1]);
  let img = source;
  if (iod > 2 * iodT) {                                                  // reduz antes (anti-serrilhado), como no treino
    const f = 2 * iodT / iod;
    img = await createImageBitmap(source, { resizeWidth: Math.round(w * f), resizeHeight: Math.round(h * f), resizeQuality: "high" });
    lm = lm.map(([x, y]) => [x * f, y * f]);
  }
  const M = similarity(lm, template);
  const cv = new OffscreenCanvas(size, size), ctx = cv.getContext("2d");
  ctx.fillStyle = "#808080"; ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingQuality = "high";
  ctx.setTransform(M.a, M.b, -M.b, M.a, M.tx, M.ty);
  ctx.drawImage(img, 0, 0);
  return ctx.getImageData(0, 0, size, size);
}

// ------------------------------------------------------------------ modelos + decisão
function rgbPlanes(face) {
  const n = face.width * face.height, x = new Float32Array(3 * n), px = face.data;
  for (let i = 0; i < n; i++) { x[i] = px[4 * i]; x[n + i] = px[4 * i + 1]; x[2 * n + i] = px[4 * i + 2]; }
  return x;
}

async function runNeural(face) {                                         // RGB, 0–255, NCHW (o resto está no grafo)
  const m = neural(), model = await ageModel();
  const t = performance.now();
  const out = await model.run({ face: new ort.Tensor("float32", rgbPlanes(face), [1, 3, face.height, face.width]) });
  return { age: out.age.data[0], p: out.p_adult.data[0], ms: performance.now() - t,
           name: `Rede neural · ${m.label}`, detail: m.description, mae: m.mae, score: m.score, tau_inf: m.tau_inf, tau_seg: m.tau_seg };
}

async function runClassical(face) {                                      // recorte RGB 128x128 -> servidor local
  const n = face.width * face.height, rgb = new Uint8Array(3 * n);
  for (let i = 0; i < n; i++) { rgb[3 * i] = face.data[4 * i]; rgb[3 * i + 1] = face.data[4 * i + 1]; rgb[3 * i + 2] = face.data[4 * i + 2]; }
  const t = performance.now();
  const r = await fetch("./api/classical", { method: "POST", body: rgb, headers: { "Content-Type": "application/octet-stream" } });
  if (!r.ok) throw new Error((await r.json()).error || r.statusText);
  const o = await r.json();
  return { age: o.age, p: o.p_adult, ms: performance.now() - t,
           name: `Clássica · ${classical.model}`, detail: classical.description, mae: classical.mae, score: classical.score,
           tau_inf: classical.tau_inf, tau_seg: classical.tau_seg };
}

function decide(r) {
  const s = r.score === "p_adult" ? r.p : r.age;
  if (s >= r.tau_seg) return ["maior", "Maior de idade"];
  if (s < r.tau_inf) return ["menor", "Menor de idade"];
  return ["inconclusivo", "Inconclusivo"];
}

const motion = () => !window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function countUp(el, to, fmt, suffix, live) {                           // número sobe até o valor final
  if (live || !motion()) { el.textContent = fmt.format(to) + suffix; return; }
  const t0 = performance.now(), dur = 700;
  const step = (t) => {
    const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
    el.textContent = fmt.format(to * e) + suffix;
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function card(r, i = 0, live = false) {
  const el = $("result-tpl").content.firstElementChild.cloneNode(true);
  el.style.setProperty("--i", i);
  if (!r) {
    el.classList.add("none");
    el.querySelector(".result-model").textContent = "Sem resultado";
    el.querySelector(".result-label").textContent = "Nenhum rosto encontrado";
    return el;
  }
  if (r.error) {
    el.classList.add("none");
    el.querySelector(".result-model").textContent = r.name;
    el.querySelector(".result-label").textContent = `Erro: ${r.error}`;
    return el;
  }
  const [cls, label] = decide(r);
  el.classList.add(cls);
  el.querySelector(".result-model").textContent = [r.name, r.frames ? `mediana de ${r.frames} quadros` : null,
    cls === "inconclusivo" ? "pedir documento" : null].filter(Boolean).join(" · ");
  el.querySelector(".result-model").title = r.detail;
  el.querySelector(".result-label").textContent = label;
  if (r.age == null) { el.querySelector(".result-age").hidden = true; el.querySelector(".r-range").textContent = "—"; }
  else {
    countUp(el.querySelector(".r-age"), Math.round(r.age), fmt0, "", live);
    // faixa provável: idade ± erro médio do modelo no teste (MAE), nunca abaixo de 0
    const m = r.mae ?? 0;
    el.querySelector(".r-range").textContent = m ? `${Math.max(0, Math.round(r.age - m))} a ${Math.round(r.age + m)} anos` : "—";
    el.querySelector(".r-range").title = m ? `idade estimada ± ${fmt1.format(m)} anos (erro médio do modelo no teste)` : "";
  }
  if (r.p == null || !Number.isFinite(r.p)) el.querySelector(".r-p").textContent = "—"; else countUp(el.querySelector(".r-p"), r.p, fmt2, "", live);
  el.querySelector(".r-ms").textContent = `${Math.round(r.ms)} ms`;
  const [lo, hi] = r.score === "p_adult" ? [0, 1] : [0, 60];
  const pos = (v) => `${(100 * Math.min(Math.max((v - lo) / (hi - lo), 0), 1)).toFixed(2)}%`;
  const z = el.querySelectorAll(".z");
  z[0].style.width = pos(r.tau_inf);
  z[1].style.width = `calc(${pos(r.tau_seg)} - ${pos(r.tau_inf)})`;
  z[2].style.flex = "1";
  const s = r.score === "p_adult" ? r.p : r.age;
  const marker = el.querySelector(".marker");
  if (live || !motion()) marker.style.left = pos(s);
  else setTimeout(() => { marker.style.left = pos(s); }, 200 + i * 110);   // desliza do 0 até o escore
  const f = r.score === "p_adult" ? fmt2 : fmt1;
  el.querySelector(".t-inf").textContent = f.format(r.tau_inf);
  el.querySelector(".t-inf").style.left = pos(r.tau_inf);
  el.querySelector(".t-seg").textContent = f.format(r.tau_seg);
  el.querySelector(".t-seg").style.left = pos(r.tau_seg);
  if (r.score !== "p_adult") { el.querySelector(".gauge-scale span:first-child").textContent = "0 anos"; el.querySelector(".gauge-scale span:last-child").textContent = "60"; }
  return el;
}

function runAll(face) {
  const jobs = [];
  if (mode.includes("B")) jobs.push(runNeural(face));
  if (mode.includes("A")) jobs.push(runClassical(face).catch((e) => ({ name: "Clássica", error: e.message })));
  return Promise.all(jobs);
}

async function evaluate(face, live = false) {
  const rs = await runAll(face);
  render(rs, live);
  return rs;
}

function render(rs, live = false) {
  $("results").classList.toggle("live", live);
  $("results").replaceChildren(...rs.map((r, i) => card(r, i, live)));
  const first = rs.find((r) => r && !r.error);
  if (first) document.body.dataset.mood = decide(first)[0]; else delete document.body.dataset.mood;
  window.dispatchEvent(new CustomEvent("age:result", { detail: { cls: first ? decide(first)[0] : null, live } }));
  $("requests").textContent = `${performance.getEntriesByType("resource").length - requestsAtReady}`;
}

function drawOverlay(ctx, det, k, w, t) {                                 // t: 0 -> 1 (animação de entrada)
  const lw = Math.max(1.5, w / 480), e = 1 - Math.pow(1 - t, 3);
  const x0 = det.x * k, y0 = det.y * k, bw = det.w * k, bh = det.h * k;
  const cx = x0 + bw / 2, cy = y0 + bh / 2, s = 1.25 - 0.25 * e;          // a caixa "fecha" sobre o rosto
  const X0 = cx - (bw / 2) * s, Y0 = cy - (bh / 2) * s, BW = bw * s, BH = bh * s, c = Math.min(BW, BH) * 0.18;
  ctx.globalAlpha = e;
  ctx.strokeStyle = "rgba(255,255,255,0.95)"; ctx.lineWidth = lw; ctx.lineCap = "round";
  ctx.beginPath();                                                       // só os cantos da caixa
  for (const [px, py, dx, dy] of [[X0, Y0, 1, 1], [X0 + BW, Y0, -1, 1], [X0, Y0 + BH, 1, -1], [X0 + BW, Y0 + BH, -1, -1]]) {
    ctx.moveTo(px + dx * c, py); ctx.lineTo(px, py); ctx.lineTo(px, py + dy * c);
  }
  ctx.stroke();
  ctx.fillStyle = "rgba(255,255,255,0.95)";
  det.lm.forEach(([x, y], j) => {
    const pj = Math.min(1, Math.max(0, (t - 0.35 - j * 0.1) / 0.3));     // os 5 pontos aparecem em sequência
    if (pj <= 0) return;
    ctx.beginPath(); ctx.arc(x * k, y * k, 1.2 * lw * (pj < 1 ? 1 + Math.sin(pj * Math.PI) * 1.2 : 1), 0, 7); ctx.fill();
  });
  ctx.globalAlpha = 1;
}

async function analyze(source, w, h, live = false) {      // devolve os resultados, ou null sem rosto
  const view = $("view"), ctx = view.getContext("2d"), drop = $("drop");
  const k = Math.min(4, 960 / Math.max(w, h));                         // amplia fotos pequenas para caber no quadro
  view.width = Math.round(w * k); view.height = Math.round(h * k);
  view.classList.remove("empty"); $("placeholder").hidden = true; drop.classList.add("has-image");
  ctx.drawImage(source, 0, 0, view.width, view.height);
  if (!live) {
    drop.classList.remove("scanning"); void drop.offsetWidth; drop.classList.add("scanning");
    window.dispatchEvent(new CustomEvent("age:scan"));
  }
  const det = await detect(source, w, h);
  if (!det) { lastFace = null; $("results").replaceChildren(card(null)); window.dispatchEvent(new CustomEvent("age:result", { detail: { cls: null, live } })); return null; }
  if (live || !motion()) drawOverlay(ctx, det, k, view.width, 1);
  else {
    const t0 = performance.now();
    const step = (t) => {
      const p = Math.min(1, (t - t0) / 650);
      ctx.drawImage(source, 0, 0, view.width, view.height);
      drawOverlay(ctx, det, k, view.width, p);
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  const face = await align(source, w, h, det.lm);
  $("face").getContext("2d").putImageData(face, 0, 0);
  $("face-fig").hidden = false;
  lastFace = face;
  return { face, rs: await evaluate(face, live) };
}

// ------------------------------------------------------------------ entradas
const HELP = {
  B: () => `${neural().description}, rodando neste navegador.`,
  A: () => `${classical.description}, no servidor Python deste computador.`,
  AB: () => "As duas soluções sobre o mesmo rosto.",
};
function setMode(m) {
  mode = m;
  const segs = [...document.querySelectorAll(".seg")];
  segs.forEach((b) => b.setAttribute("aria-checked", String(b.dataset.mode === m)));
  const ind = document.querySelector(".seg-indicator");
  if (ind) ind.style.transform = `translateX(${segs.findIndex((b) => b.dataset.mode === m) * 100}%)`;
  $("mode-help").textContent = HELP[m]();
  $("variant").hidden = !m.includes("B");
  if (stream) frames = [];                                               // câmera: recomeça a coleta no novo modo
  else if (finalFaces.length) finalize(finalFaces);                      // estimativa final: refaz com os mesmos quadros
  else if (lastFace) evaluate(lastFace);
}
for (const b of document.querySelectorAll(".seg")) b.addEventListener("click", () => setMode(b.dataset.mode));

async function setVariant(v) {                                           // Original | Ajustada pelo Claude Opus
  variant = v;
  try { localStorage.setItem("versao-rede", v); } catch { /* modo privado */ }
  for (const b of document.querySelectorAll(".vchip")) b.setAttribute("aria-checked", String(b.dataset.variant === v));
  if (!ageModels[v]) {
    $("status").textContent = `Carregando a versão "${neural().label}" (${neural().model_mb.toFixed(0)} MB)…`;
    $("status").classList.add("loading");
    await ageModel(v);
    $("status").classList.remove("loading");
    $("status").textContent = "Pronto.";
  }
  setMode(mode);                                                         // reavalia o rosto atual com a nova versão
}
for (const b of document.querySelectorAll(".vchip")) b.addEventListener("click", () => { if (variant !== b.dataset.variant) setVariant(b.dataset.variant); });

async function openFile(f) {
  if (!f || !f.type.startsWith("image/") || $("file").disabled) return;
  if (stream) stopCamera();
  finalFaces = [];
  const bmp = await createImageBitmap(f);
  await analyze(bmp, bmp.width, bmp.height);
}
$("file").addEventListener("change", (e) => openFile(e.target.files[0]));
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); openFile(e.dataTransfer.files[0]); });

// Câmera: cada quadro dá uma estimativa que oscila. A página mostra a prévia ao vivo e, depois de FRAMES quadros
// com rosto (~5 s), para a câmera e mostra a estimativa final: mediana da idade e de P(≥ 18) de cada modelo.
const FRAMES = 15;
let stream = null, timer = null, frames = [], finalFaces = [];
const mirror = document.createElement("canvas");
const median = (xs) => { const v = xs.filter((x) => x != null && Number.isFinite(x)).sort((a, b) => a - b);
  return v.length ? (v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2) : null; };

function aggregate(list) {                                               // list: [[r_modelo1, r_modelo2], ...] por quadro
  return list[0].map((r0, i) => {
    const rs = list.map((rs) => rs[i]).filter((r) => r && !r.error);
    if (!rs.length) return r0;
    return { ...rs[0], age: median(rs.map((r) => r.age)), p: median(rs.map((r) => r.p)),
             ms: rs.reduce((s, r) => s + r.ms, 0) / rs.length, frames: rs.length };
  });
}

async function finalize(faces) {                                         // reavalia os quadros guardados (troca de modo)
  $("status").textContent = "Recalculando com os quadros guardados…";
  const list = [];
  for (const f of faces) list.push(await runAll(f));
  render(aggregate(list));
  $("status").textContent = `Estimativa final: mediana de ${faces.length} quadros.`;
}

function progress(n) {
  const bar = $("cam-progress");
  bar.hidden = n == null;
  if (n != null) bar.firstElementChild.style.width = `${(100 * n) / FRAMES}%`;
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null; clearInterval(timer); progress(null);
  $("camera").textContent = "Usar câmera";
}

$("camera").addEventListener("click", async () => {
  const video = $("video");
  if (stream) { stopCamera(); $("status").textContent = "Câmera parada."; return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
  } catch (e) { $("status").textContent = `Não consegui abrir a câmera: ${e.message}`; return; }
  video.srcObject = stream; await video.play();
  $("camera").textContent = "Parar câmera";
  frames = []; finalFaces = []; progress(0);
  $("status").textContent = `Olhe para a câmera… 0/${FRAMES}`;
  let busy = false;
  timer = setInterval(async () => {
    if (busy || !stream || !video.videoWidth) return;
    busy = true;
    try {
      // espelha o quadro, como num espelho ou numa chamada de vídeo (a câmera frontal entrega a imagem "como os outros veem")
      const w = video.videoWidth, h = video.videoHeight;
      if (mirror.width !== w || mirror.height !== h) { mirror.width = w; mirror.height = h; }
      const mctx = mirror.getContext("2d");
      mctx.setTransform(-1, 0, 0, 1, w, 0);
      mctx.drawImage(video, 0, 0, w, h);
      const bmp = await createImageBitmap(mirror);
      const out = await analyze(bmp, w, h, true);
      if (!stream) return;
      if (!out) { $("status").textContent = `Nenhum rosto no quadro… ${frames.length}/${FRAMES}`; return; }
      frames.push(out);
      progress(frames.length);
      $("status").textContent = `Estimando… ${frames.length}/${FRAMES} quadros`;
      if (frames.length >= FRAMES) {
        finalFaces = frames.map((f) => f.face);
        const final = aggregate(frames.map((f) => f.rs));
        stopCamera();
        render(final);                                                   // resultado final, com as animações normais
        $("status").textContent = `Estimativa final: mediana de ${FRAMES} quadros. "Usar câmera" faz outra.`;
      }
    } finally { busy = false; }
  }, 300);
});

// "Como decide" e "Privacidade": diálogos modais centrados (fecham com Esc, no ×, ou clicando fora)
for (const btn of document.querySelectorAll("[data-dialog]")) {
  const dlg = $(btn.dataset.dialog);
  btn.addEventListener("click", () => {
    $("requests").textContent = `${performance.getEntriesByType("resource").length - requestsAtReady}`;
    dlg.showModal();
  });
  dlg.addEventListener("click", (e) => { if (e.target === dlg || e.target.closest(".dlg-close")) dlg.close(); });
}

$("view").classList.add("empty");
init();
