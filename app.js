// كاشف - mobile behavioral analysis. Everything runs on the device.
{
const $ = id => document.getElementById(id);
const STEP = 1 / 15;                 // analyse 15 frames per second of video
const MAXSIDE = 480;                 // analysis resolution
const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3";
const MODELS = "https://storage.googleapis.com/mediapipe-models";

// ---------- features: weight, direction (1 = only increase counts), min std, Arabic label
const FEATURES = {
  blink_rate: [1, 0, 4, "معدل الرمش"], gaze_away: [1, 1, .08, "تجنب النظر"],
  head_motion: [.8, 0, 4, "حركة الرأس"], lip_press: [1, 1, .05, "ضغط الشفتين"],
  brow_tension: [.7, 1, .05, "توتر الحاجبين"], face_energy: [.6, 0, .15, "نشاط الوجه"],
  micro_rate: [1, 1, 1.5, "التعابير الدقيقة"], smile_asym: [.5, 1, .04, "عدم تماثل الابتسامة"],
  masked_smile: [.5, 1, .08, "ابتسامة مصطنعة"], self_touch: [.8, 1, .08, "لمس الوجه"],
  fidget: [.8, 0, .08, "التململ"], shoulder_raise: [.4, 0, .05, "رفع الكتفين"],
  heart_rate: [1, 1, 4, "نبض القلب"], pitch: [.8, 1, 8, "طبقة الصوت"],
  pitch_var: [.4, 0, .03, "تذبذب الصوت"], pause_ratio: [.5, 0, .1, "التوقفات"],
};
const EMO_AR = { happy: "فرح", surprise: "مفاجأة", fear: "خوف", anger: "غضب", disgust: "اشمئزاز", sadness: "حزن", contempt: "احتقار", neutral: "محايد" };
const EMOTIONS = {
  happy: [["mouthSmileLeft", .5], ["mouthSmileRight", .5], ["cheekSquintLeft", .25], ["cheekSquintRight", .25]],
  surprise: [["eyeWideLeft", .3], ["eyeWideRight", .3], ["browOuterUpLeft", .25], ["browOuterUpRight", .25], ["jawOpen", .4]],
  fear: [["eyeWideLeft", .3], ["eyeWideRight", .3], ["browInnerUp", .5], ["mouthStretchLeft", .3], ["mouthStretchRight", .3]],
  anger: [["browDownLeft", .5], ["browDownRight", .5], ["eyeSquintLeft", .25], ["eyeSquintRight", .25], ["mouthPressLeft", .2], ["mouthPressRight", .2]],
  disgust: [["noseSneerLeft", .6], ["noseSneerRight", .6], ["mouthUpperUpLeft", .3], ["mouthUpperUpRight", .3]],
  sadness: [["mouthFrownLeft", .5], ["mouthFrownRight", .5], ["browInnerUp", .5]],
};
const R_EYE = { o: 33, i: 133, t: 159, b: 145, ir: 468 }, L_EYE = { o: 263, i: 362, t: 386, b: 374, ir: 473 };
const DRAW = [33, 133, 159, 145, 263, 362, 386, 374, 61, 291, 0, 17, 13, 14, 70, 105, 107, 336, 334, 300, 1, 152];
const EDGES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];

const level = i => i < 25 ? ["ضمن الطبيعي", "ok"] : i < 50 ? ["انحراف متوسط", "mid"] : ["انحراف مرتفع", "hi"];
const mean = a => a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0;
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// ---------- app state (kept across page reloads)
let state = { baseline: null, questions: [] };
let busy = false;

// ---------- UI helpers
const cv = $("cv"), ctx = cv.getContext("2d", { willReadFrequently: true });
const setStat = s => $("stat").textContent = s;
const setBar = p => $("barI").style.width = (100 * Math.max(0, Math.min(1, p))).toFixed(1) + "%";
function setBig(v) {
  const b = $("big");
  if (v == null) { b.textContent = "—"; b.style.color = "#fff"; return; }
  b.textContent = Math.round(v);
  b.style.color = v < 25 ? "#fff" : v < 50 ? "#ffb020" : "#ff5a14";
}

// ---------- engine (MediaPipe, shipped with the page)
let engineP = null;
async function fetchBuf(path, name) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(name + ": " + r.status);
  const total = +r.headers.get("content-length") || 0;
  if (!r.body) return new Uint8Array(await r.arrayBuffer());
  const rd = r.body.getReader(), parts = []; let got = 0;
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    parts.push(value); got += value.length;
    setStat(`تحميل ${name}: ${(got / 1048576).toFixed(1)} ميغابايت`);
    if (total) setBar(got / total);
  }
  const out = new Uint8Array(got); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
function engine() {
  if (engineP) return engineP;
  engineP = (async () => {
    setStat("تحميل محرك التحليل…");
    const { FaceLandmarker, PoseLandmarker } = await import(MP + "/vision_bundle.mjs");
    const fs = {
      wasmLoaderPath: MP + "/wasm/vision_wasm_internal.js",
      wasmBinaryPath: MP + "/wasm/vision_wasm_internal.wasm",
    };
    const faceBuf = await fetchBuf(MODELS + "/face_landmarker/face_landmarker/float16/1/face_landmarker.task", "نموذج الوجه");
    const poseBuf = await fetchBuf(MODELS + "/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task", "نموذج الجسم");
    setStat("تشغيل المحرك…");
    const make = async (C, buf, extra) => {
      for (const delegate of ["GPU", "CPU"]) {
        try { return await C.createFromOptions(fs, { baseOptions: { modelAssetBuffer: buf, delegate }, runningMode: "VIDEO", ...extra }); }
        catch (e) { if (delegate === "CPU") throw e; }
      }
    };
    const face = await make(FaceLandmarker, faceBuf, { numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true });
    let pose = null;
    try { pose = await make(PoseLandmarker, poseBuf, { numPoses: 1 }); } catch (e) { console.warn("pose disabled", e); }
    return { face, pose };
  })();
  engineP.catch(() => { engineP = null; });
  return engineP;
}

// ---------- per-clip analysers
class Micro {
  constructor() { this.slow = {}; this.on = {}; this.last = null; }
  update(t, sc) {
    const ev = [], dt = this.last == null ? STEP : Math.max(1e-3, t - this.last), a = 1 - Math.exp(-dt / 2);
    this.last = t;
    for (const k in sc) {
      const v = sc[k], s = this.slow[k] ?? v, act = v - s > .18;
      if (act && !(k in this.on)) this.on[k] = t;
      else if (!act && k in this.on) { const d = t - this.on[k]; delete this.on[k]; if (d >= .04 && d <= .5) ev.push([k, d]); }
      this.slow[k] = act ? s : s + a * (v - s);
    }
    return ev;
  }
}

class Heart {
  constructor() { this.buf = []; this.bpm = null; this.q = 0; this.lastCalc = -9; }
  add(t, rgb) {
    this.buf.push([t, ...rgb]);
    while (this.buf.length && t - this.buf[0][0] > 12) this.buf.shift();
    if (t - this.lastCalc >= 1) { this.lastCalc = t; this.calc(); }
  }
  calc() {
    const b = this.buf; if (b.length < 60 || b[b.length - 1][0] - b[0][0] < 6) return;
    const fs = 15, t0 = b[0][0], n = Math.floor((b[b.length - 1][0] - t0) * fs);
    const ch = [[], [], []]; let j = 0;
    for (let i = 0; i < n; i++) {
      const t = t0 + i / fs;
      while (j < b.length - 2 && b[j + 1][0] < t) j++;
      const p = b[j], q = b[j + 1], f = (t - p[0]) / Math.max(1e-6, q[0] - p[0]);
      for (let c = 0; c < 3; c++) ch[c].push(p[c + 1] + f * (q[c + 1] - p[c + 1]));
    }
    const l = Math.round(1.6 * fs), H = new Float64Array(n);
    for (let s = 0; s + l <= n; s++) {
      const mu = [0, 1, 2].map(c => mean(ch[c].slice(s, s + l)));
      if (mu.some(m => !m)) continue;
      const S0 = [], S1 = [];
      for (let k = s; k < s + l; k++) {
        const r = ch[0][k] / mu[0], g = ch[1][k] / mu[1], bl = ch[2][k] / mu[2];
        S0.push(g - bl); S1.push(-2 * r + g + bl);
      }
      const a = std(S1) ? std(S0) / std(S1) : 0, h = S0.map((x, k) => x + a * S1[k]), hm = mean(h);
      for (let k = 0; k < l; k++) H[s + k] += h[k] - hm;
    }
    // detrend (moving average) + Hann window, then DFT over 0.75-3 Hz
    const w = Math.round(fs * 1.5), d = [];
    for (let i = 0; i < n; i++) { let s = 0, c = 0; for (let k = Math.max(0, i - w); k < Math.min(n, i + w); k++) { s += H[k]; c++; } d.push((H[i] - s / c) * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1)))); }
    let best = 0, bf = 0, tot = 0; const pw = [];
    for (let f = 0.75; f <= 3.0; f += 0.0125) {
      let re = 0, im = 0;
      for (let i = 0; i < n; i++) { const ph = 2 * Math.PI * f * i / fs; re += d[i] * Math.cos(ph); im -= d[i] * Math.sin(ph); }
      const p = re * re + im * im; pw.push([f, p]); tot += p;
      if (p > best) { best = p; bf = f; }
    }
    if (!tot) return;
    this.q = pw.filter(([f]) => Math.abs(f - bf) < .1).reduce((s, [, p]) => s + p, 0) / tot;
    this.bpm = this.bpm == null ? bf * 60 : .7 * this.bpm + .3 * bf * 60;
  }
}

function gaze(P, e) {
  const o = P[e.o], i = P[e.i], t = P[e.t], b = P[e.b], r = P[e.ir];
  const w = dist(i, o) + 1e-6, hgt = dist(b, t) + 1e-6;
  const h = ((r[0] - o[0]) * (i[0] - o[0]) + (r[1] - o[1]) * (i[1] - o[1])) / (w * w);
  const v = ((r[0] - t[0]) * (b[0] - t[0]) + (r[1] - t[1]) * (b[1] - t[1])) / (hgt * hgt);
  return [h, v];
}

function faceStep(res, W, H, t, st) {
  if (!res.faceLandmarks?.length) { st.prevPose = st.prevBs = null; return null; }
  const P = res.faceLandmarks[0].map(p => [p.x * W, p.y * H]);
  const cats = res.faceBlendshapes[0].categories, bs = {};
  for (const c of cats) bs[c.categoryName] = c.score;
  const g = k => bs[k] || 0, m = { P };
  const closure = (g("eyeBlinkLeft") + g("eyeBlinkRight")) / 2;
  m.blink = 0;
  if (!st.closed && closure > .55) { st.closed = true; m.blink = 1; } else if (st.closed && closure < .35) st.closed = false;
  const [rh, rv] = gaze(P, R_EYE), [lh, lv] = gaze(P, L_EYE);
  m.gaze_h = (rh + lh) / 2 - .5; m.gaze_v = (rv + lv) / 2 - .5;
  let yaw = 0, pitch = 0, roll = 0;
  const M = res.facialTransformationMatrixes?.[0]?.data;
  if (M) { const R = (r, c) => M[c * 4 + r]; pitch = Math.atan2(R(2, 1), R(2, 2)) * 57.3; yaw = Math.asin(Math.max(-1, Math.min(1, -R(2, 0)))) * 57.3; roll = Math.atan2(R(1, 0), R(0, 0)) * 57.3; }
  const dt = st.prevT == null ? null : Math.max(1e-3, t - st.prevT);
  m.head_speed = st.prevPose && dt ? Math.hypot(yaw - st.prevPose[0], pitch - st.prevPose[1], roll - st.prevPose[2]) / dt : 0;
  st.prevPose = [yaw, pitch, roll];
  m.gaze_away = (Math.abs(m.gaze_h) > .13 || Math.abs(yaw) > 18 || Math.abs(pitch) > 18 || m.gaze_v > .25) ? 1 : 0;
  m.lip_press = Math.max((g("mouthPressLeft") + g("mouthPressRight")) / 2, (g("mouthRollLower") + g("mouthRollUpper")) / 2);
  m.brow = Math.max((g("browDownLeft") + g("browDownRight")) / 2, g("browInnerUp"));
  const smile = (g("mouthSmileLeft") + g("mouthSmileRight")) / 2;
  m.smile_asym = Math.abs(g("mouthSmileLeft") - g("mouthSmileRight"));
  const cheek = (g("cheekSquintLeft") + g("cheekSquintRight") + g("eyeSquintLeft") + g("eyeSquintRight")) / 4;
  m.masked_smile = smile > .35 && cheek < .15 ? 1 : 0;
  const vec = cats.map(c => c.score);
  m.face_energy = st.prevBs && dt ? mean(vec.map((v, i) => Math.abs(v - st.prevBs[i]))) / dt : 0;
  st.prevBs = vec; st.prevT = t;
  const emo = {};
  for (const k in EMOTIONS) emo[k] = Math.min(1, EMOTIONS[k].reduce((s, [n, w]) => s + g(n) * w, 0));
  emo.contempt = Math.min(1, m.smile_asym * 2);
  const top = Object.entries(emo).sort((a, b) => b[1] - a[1])[0];
  m.emotion = top[1] > .25 ? top[0] : "neutral";
  m.micro = st.micro.update(t, emo);
  // rPPG regions: forehead + both cheeks
  const fy1 = P[10][1], fy2 = P[151][1], r = Math.max(4, dist(P[33], P[133]) * .45);
  m.rois = [[P[67][0], fy1 + (fy2 - fy1) * .25, P[297][0], fy2], [P[50][0] - r, P[50][1] - r, P[50][0] + r, P[50][1] + r], [P[280][0] - r, P[280][1] - r, P[280][0] + r, P[280][1] + r]]
    .map(b => b.map(Math.round));
  return m;
}

function poseStep(res, W, H, t, st) {
  if (!res?.landmarks?.length) { st.pprev = null; return null; }
  const L = res.landmarks[0], P = L.map(p => [p.x * W, p.y * H]), vis = L.map(p => p.visibility ?? 1);
  if (vis[11] < .5 || vis[12] < .5) { st.pprev = null; return { P }; }
  const sc = dist(P[11], P[12]) + 1e-6, m = { P }, idx = [11, 12, 13, 14, 15, 16];
  if (st.pprev) {
    const dt = Math.max(1e-3, t - st.pprevT), sp = idx.filter(i => vis[i] > .5).map(i => dist(P[i], st.pprev[i]) / sc / dt);
    m.fidget = sp.length ? mean(sp) : 0;
  } else m.fidget = 0;
  st.pprev = P; st.pprevT = t;
  m.self_touch = [15, 16, 17, 18, 19, 20].some(i => vis[i] > .5 && Math.min(...[0, 9, 10].map(f => dist(P[i], P[f]))) < .45 * sc) ? 1 : 0;
  m.shoulder_raise = (P[0][1] - (P[11][1] + P[12][1]) / 2) / sc;
  return m;
}

function roiMean(rois, W, H) {
  const acc = [0, 0, 0]; let n = 0;
  for (let [x1, y1, x2, y2] of rois) {
    x1 = Math.max(0, x1); y1 = Math.max(0, y1); x2 = Math.min(W, x2); y2 = Math.min(H, y2);
    if (x2 - x1 < 4 || y2 - y1 < 4) continue;
    const d = ctx.getImageData(x1, y1, x2 - x1, y2 - y1).data;
    let r = 0, g = 0, b = 0; const c = d.length / 4;
    for (let i = 0; i < d.length; i += 4) { r += d[i]; g += d[i + 1]; b += d[i + 2]; }
    acc[0] += r / c; acc[1] += g / c; acc[2] += b / c; n++;
  }
  return n ? acc.map(v => v / n) : null;
}

function features(t, F, B, blinks, micros, heart) {
  const f = {}, span = Math.min(30, t);
  if (span >= 8) {
    f.blink_rate = blinks.filter(x => t - x <= 30).length * 60 / span;
    f.micro_rate = micros.filter(x => t - x <= 30).length * 60 / span;
  }
  const fw = F.filter(x => t - x.t <= 3).map(x => x.m);
  if (fw.length >= 5) {
    const a = k => mean(fw.map(m => m[k]));
    Object.assign(f, { gaze_away: a("gaze_away"), head_motion: a("head_speed"), lip_press: a("lip_press"), brow_tension: a("brow"), face_energy: a("face_energy"), smile_asym: a("smile_asym"), masked_smile: a("masked_smile") });
  }
  const bw = B.filter(x => t - x.t <= 3 && x.m.fidget != null).map(x => x.m);
  if (bw.length >= 5) Object.assign(f, { self_touch: mean(bw.map(m => m.self_touch)), fidget: mean(bw.map(m => m.fidget)), shoulder_raise: mean(bw.map(m => m.shoulder_raise)) });
  if (heart.bpm && heart.q >= .25) f.heart_rate = heart.bpm;
  return f;
}

// ---------- voice from the video's audio track
// Way 1: decode the file's audio directly (fast). Some phones refuse a low sample rate or a video container.
async function decodeFile(file) {
  const buf = await file.arrayBuffer(), AC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  let last;
  for (const rate of [16000, 22050, 44100]) {
    try {
      const c = new AC(1, rate, rate);
      const ab = await new Promise((ok, no) => { const p = c.decodeAudioData(buf.slice(0), ok, no); p && p.then && p.then(ok, no); });
      return { x: ab.getChannelData(0), sr: ab.sampleRate };
    } catch (e) { last = e; }
  }
  throw last || new Error("decode");
}
// Way 2: play the video silently and record what its audio track outputs (works everywhere, takes real time).
// Playback is armed inside the tap that picked the file (phones block it otherwise) and run only after the
// frame analysis, so nothing competes with it and no audio is dropped.
function startAudioTap(file) {
  try {
    const AC = window.AudioContext || window.webkitAudioContext, ac = new AC();
    const el = document.createElement("video");
    el.playsInline = true; el.setAttribute("playsinline", ""); el.preload = "auto";
    el.src = URL.createObjectURL(file);
    const src = ac.createMediaElementSource(el), proc = ac.createScriptProcessor(4096, 1, 1), mute = ac.createGain();
    mute.gain.value = 0;                       // nothing is heard
    src.connect(proc); proc.connect(mute); mute.connect(ac.destination);
    let chunks = [], recording = false, finish = null, closed = false;
    proc.onaudioprocess = e => { if (recording && !el.paused && !el.ended && el.currentTime > 0) chunks.push([el.currentTime, new Float32Array(e.inputBuffer.getChannelData(0))]); };
    const close = () => { if (closed) return; closed = true; recording = false; try { el.pause(); proc.disconnect(); ac.close(); } catch (e) {} URL.revokeObjectURL(el.src); };
    const end = () => {
      if (!finish) return close();
      const sr = ac.sampleRate, n = chunks.length ? Math.round(chunks[chunks.length - 1][0] * sr) : 0;
      const x = new Float32Array(Math.max(0, n)).fill(NaN);   // NaN = audio that was not captured
      for (const [t, c] of chunks) { const o = Math.max(0, Math.min(n, Math.round(t * sr)) - c.length); x.set(c.subarray(0, Math.min(c.length, n - o)), o); }
      close(); const f = finish; finish = null;
      f(chunks.length * 4096 > sr ? { x, sr } : null);
    };
    el.onended = end; el.onerror = end;
    el.addEventListener("playing", () => { if (!recording) el.pause(); }, { once: true });
    ac.resume && ac.resume();
    const p = el.play(); p && p.catch && p.catch(() => {});
    return {
      stop: close,
      run() {
        if (closed) return Promise.resolve(null);
        return new Promise(r => {
          finish = r; chunks = []; recording = true;
          ac.resume && ac.resume(); el.currentTime = 0;
          const q = el.play(); q && q.catch && q.catch(end);
        });
      },
    };
  } catch (e) { return null; }
}
function audioStart(file, tap, pre) {      // begins decoding at once; returns a function that finishes the job
  if (pre) { tap && tap.stop(); return async () => { try { return analyseAudio(pre.x, pre.sr); } catch (e) { return { err: "analyse" }; } }; }
  const dec = decodeFile(file).then(a => { tap && tap.stop(); return a; }, e => ({ fail: e && e.name || "decode" }));
  return async () => {
    let a = await dec, why = a.fail;
    if (why) { a = null; if (tap) { live.step("يستخرج الصوت بتشغيل الفيديو بصمت (قد يأخذ مدة الفيديو)…"); a = await tap.run(); } }
    if (!a) return { err: why || "none" };
    try { return analyseAudio(a.x, a.sr); } catch (e) { console.warn(e); return { err: "analyse" }; }
  };
}
function analyseAudio(x, sr) {
  if (sr > 24000) {                          // downsample to keep pitch tracking fast
    const k = Math.round(sr / 16000), y = new Float32Array(Math.floor(x.length / k));
    for (let i = 0; i < y.length; i++) { let s = 0; for (let j = 0; j < k; j++) s += x[i * k + j]; y[i] = s / k; }
    x = y; sr = sr / k;
  }
  const n = Math.round(sr * .04), fr = [];
  for (let s = 0; s + n <= x.length; s += n) {
    let e = 0; for (let i = s; i < s + n; i++) e += x[i] * x[i];
    fr.push({ t: s / sr, rms: Math.sqrt(e / n), miss: isNaN(e) });
  }
    if (!fr.length) return { err: "empty" };
    const sorted = fr.filter(f => !f.miss).map(f => f.rms).sort((a, b) => a - b), noise = sorted[Math.floor(sorted.length * .1)];
    const loud = sorted[Math.floor(sorted.length * .95)];
    const thr = Math.max(.005, Math.min(noise * 3, loud * .3)), lo = Math.floor(sr / 400), hi = Math.floor(sr / 75);
    let run = 0, rs = 0, latency = null;
    fr.forEach(f => {
      if (f.miss) { f.v = false; f.p = 0; return; }   // not captured: neither speech nor silence
      f.v = f.rms > thr; f.p = 0;
      run = f.v ? run + 1 : 0;
      if (run === 1) rs = f.t;
      if (run === 5 && latency == null) latency = rs;
      if (!f.v) return;
      const s = Math.round(f.t * sr); let m = 0;
      for (let i = s; i < s + n; i++) m += x[i]; m /= n;
      let r0 = 0; for (let i = s; i < s + n; i++) r0 += (x[i] - m) ** 2;
      let best = 0, bk = 0;
      for (let k2 = lo; k2 < Math.min(hi, n - 1); k2++) { let r = 0; for (let i = s; i + k2 < s + n; i++) r += (x[i] - m) * (x[i + k2] - m); if (r > best) { best = r; bk = k2; } }
      if (r0 > 0 && best / r0 > .45 && bk) f.p = sr / bk;
    });
    if (!fr.some(f => f.v)) return { err: "silent" };
    return { fr, latency };
}
function voiceAt(a, t) {
  if (!a || !a.fr) return {};
  const w = a.fr.filter(f => !f.miss && f.t <= t && t - f.t <= 4);
  if (w.length < 20) return {};
  const v = w.filter(f => f.v), p = v.map(f => f.p).filter(Boolean).sort((x, y) => x - y), o = { pause_ratio: 1 - v.length / w.length };
  if (p.length >= 5) { o.pitch = p[p.length >> 1]; o.pitch_var = std(p) / mean(p); }
  return o;
}

// ---------- scoring against the baseline
function score(f, bl) {
  let tot = 0, ws = 0; const c = {};
  for (const k in f) {
    if (!(k in bl.mean)) continue;
    const [w, dir] = FEATURES[k], z = (f[k] - bl.mean[k]) / bl.std[k];
    let x = Math.min(4, dir ? Math.max(0, z) : Math.abs(z));
    x = Math.max(0, x - 1) / 3;              // |z| < 1 is normal noise
    c[k] = [z, x]; tot += w * x; ws += w;
  }
  return { raw: ws ? 100 * tot / ws : 0, c };
}


// ---------- live narration: what the analysis is seeing right now
const fmt = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const live = {
  start(title) {
    $("live").hidden = false; $("log").innerHTML = "";
    this.title = title; this.s = { hold: {}, emoC: null, emoT: 0, hrT: -9 }; this.items = []; this.lastR = -1; this.flash = null; this.blinks = 0;
    this.add(0, `بدأ تحليل ${title}`);
  },
  add(t, txt, hot) {
    this.items.unshift([t, txt, hot]);
    if (this.items.length > 60) this.items.pop();
    if (hot) this.flash = [txt, t];
    const li = document.createElement("li");
    const tm = document.createElement("time"); tm.textContent = fmt(t);
    const sp = document.createElement("span"); sp.textContent = txt; if (hot) sp.className = "hot";
    li.append(tm, sp); $("log").prepend(li);
    while ($("log").children.length > 60) $("log").lastChild.remove();
  },
  // a state must hold for a few frames before it counts, so flicker is not logged
  edge(t, key, on, msgOn, msgOff, hot = true) {
    const h = this.s.hold, k = h[key] || (h[key] = { on: false, n: 0 });
    if (on === k.on) { k.n = 0; return k.on; }
    if (++k.n < (on ? 3 : 5)) return k.on;
    k.on = on; k.n = 0;
    if (on && msgOn) this.add(t, msgOn, hot); else if (!on && msgOff) this.add(t, msgOff);
    return on;
  },
  frame(t, dur, frame, total, fm, pm, heart) {
    const s = this.s;
    const face = this.edge(t, "face", !fm, "الوجه خرج من الإطار", "الوجه ظاهر مرة أخرى") ? false : !!fm;
    let st = {};
    if (fm) {
      if (fm.blink) this.blinks++;
      st.gaze = this.edge(t, "gaze", !!fm.gaze_away, "نظر بعيداً عن الكاميرا", "عاد للنظر إلى الكاميرا");
      st.lip = this.edge(t, "lip", fm.lip_press > .35, "ضغط الشفتين");
      st.brow = this.edge(t, "brow", fm.brow > .45, "شدّ الحاجبين");
      st.head = this.edge(t, "head", fm.head_speed > 45, "حركة رأس سريعة", null, false);
      this.edge(t, "mask", !!fm.masked_smile, "ابتسامة بلا مشاركة العينين");
      for (const [k, d] of fm.micro) this.add(t, `تعبير دقيق: ${EMO_AR[k]} (${Math.round(d * 1000)} ملّي ثانية)`, true);
      if (fm.emotion !== s.emoC) { s.emoC = fm.emotion; s.emoT = t; }
      else if (t - s.emoT > .6 && fm.emotion !== s.emo) { if (s.emo !== undefined || fm.emotion !== "neutral") this.add(t, `الانفعال: ${EMO_AR[fm.emotion]}`, false); s.emo = fm.emotion; }
    }
    if (pm && pm.fidget != null) {
      s.touch = this.edge(t, "touch", !!pm.self_touch, "لمس الوجه باليد");
      s.fidget = this.edge(t, "fidget", pm.fidget > .6, "تململ في الجسم");
      s.poseT = t;
    } else if (pm || t - (s.poseT ?? -9) > .5) s.touch = s.fidget = null;  // pose runs every other frame
    st.touch = s.touch; st.fidget = s.fidget;
    const hr = heart.bpm && heart.q >= .25 ? Math.round(heart.bpm) : null;
    if (hr && t >= 8 && t - s.hrT >= 5) { s.hrT = t; this.add(t, `النبض ${hr} نبضة/دقيقة`); }
    // on-video label for the latest notable event
    if (this.flash && t - this.flash[1] < 1.2) {
      ctx.font = "600 16px 'IBM Plex Sans Arabic',sans-serif"; ctx.textAlign = "center";
      const w = ctx.measureText(this.flash[0]).width + 20, x = cv.width / 2, y = cv.height - 18;
      ctx.fillStyle = "rgba(0,0,0,.65)"; ctx.fillRect(x - w / 2, y - 20, w, 28);
      ctx.fillStyle = "#ffb020"; ctx.fillText(this.flash[0], x, y);
    }
    if (t - this.lastR < .25) return;
    this.lastR = t;
    $("liveStep").textContent = `يحلل ${this.title}: الإطار ${frame} من ${total} · ${fmt(t)} من ${fmt(dur)}`;
    const rate = t > 8 ? ` (${Math.round(this.blinks * 60 / t)}/د)` : "";
    const rows = [
      ["الوجه", face ? "ظاهر" : "غير ظاهر", !face],
      ["النظر", !fm ? "—" : st.gaze ? "بعيداً عن الكاميرا" : "إلى الكاميرا", st.gaze],
      ["الرمشات", this.blinks + rate, false],
      ["الرأس", !fm ? "—" : st.head ? "حركة سريعة" : fm.head_speed > 15 ? "يتحرك" : "ثابت", st.head],
      ["الشفتان", !fm ? "—" : st.lip ? "مضغوطة" : "طبيعية", st.lip],
      ["الحاجبان", !fm ? "—" : st.brow ? "مشدودة" : "طبيعية", st.brow],
      ["الانفعال", fm ? EMO_AR[fm.emotion] : "—", fm && fm.emotion !== "neutral" && fm.emotion !== "happy"],
      ["اليدان", st.touch == null ? "غير ظاهرة" : st.touch ? "تلمس الوجه" : "بعيدة عن الوجه", st.touch],
      ["الجسم", st.fidget == null ? "غير ظاهر" : st.fidget ? "يتململ" : "ثابت", st.fidget],
      ["النبض", hr ? hr + " ن/د" : t < 7 ? "يجمع إشارة…" : "إشارة ضعيفة", false],
    ];
    $("sig").innerHTML = rows.map(([k, v, on]) => `<div class="${on ? "on" : ""}">${k}<b>${esc(v)}</b></div>`).join("");
  },
  step(txt) { $("liveStep").textContent = txt; },
};

// ---------- analyse one video file
const once = (el, ev) => new Promise((ok, no) => { const f = () => { el.removeEventListener(ev, f); el.removeEventListener("error", e); ok(); }, e = () => { el.removeEventListener(ev, f); no(new Error("video")); }; el.addEventListener(ev, f); el.addEventListener("error", e); });
let gts = 0;

async function analyse(file, onSample, title, tap, pre) {
  const eng = await engine();
  const v = document.createElement("video");
  v.muted = true; v.playsInline = true; v.preload = "auto";
  v.src = URL.createObjectURL(file);
  await once(v, "loadedmetadata");
  if (!isFinite(v.duration)) { v.currentTime = 1e7; await once(v, "durationchange").catch(() => {}); }
  try { await v.play(); v.pause(); } catch (e) {}
  const dur = v.duration;
  if (!isFinite(dur) || dur < 3) throw new Error("short");
  const s = Math.min(1, MAXSIDE / Math.max(v.videoWidth, v.videoHeight)), W = Math.round(v.videoWidth * s), H = Math.round(v.videoHeight * s);
  cv.width = W; cv.height = H; cv.style.display = "block"; $("ph").style.display = "none";
  const audioDone = audioStart(file, tap, pre);
  live.start(title);
  const total = Math.floor((dur - 0.07) / STEP) + 1;
  const st = { micro: new Micro() }, heart = new Heart(), F = [], B = [], blinks = [], micros = [], samples = [];
  const emoCount = {}; let faceFrames = 0, frames = 0, nextSample = 3, lastMicro = null;
  for (let t = 0.05; t < dur - 0.02; t += STEP) {
    v.currentTime = t; await once(v, "seeked");
    ctx.drawImage(v, 0, 0, W, H); frames++;
    gts += 67;
    const fm = faceStep(eng.face.detectForVideo(cv, gts), W, H, t, st);
    let pm = null;
    if (eng.pose && frames % 2 === 0) pm = poseStep(eng.pose.detectForVideo(cv, gts), W, H, t, st);
    if (fm) {
      faceFrames++; F.push({ t, m: fm });
      if (fm.blink) blinks.push(t);
      for (const ev of fm.micro) { micros.push(t); lastMicro = [ev[0], t]; }
      emoCount[fm.emotion] = (emoCount[fm.emotion] || 0) + 1;
      const rgb = roiMean(fm.rois, W, H); if (rgb) heart.add(t, rgb);
    }
    if (pm?.fidget != null) B.push({ t, m: pm });
    while (F.length && t - F[0].t > 30) F.shift();
    while (B.length && t - B[0].t > 5) B.shift();
    // overlay
    if (pm?.P) { ctx.strokeStyle = "#ffb020"; ctx.lineWidth = 2; for (const [a, b] of EDGES) { ctx.beginPath(); ctx.moveTo(...pm.P[a]); ctx.lineTo(...pm.P[b]); ctx.stroke(); } }
    if (fm) {
      ctx.fillStyle = "#4dffb0"; for (const i of DRAW) { ctx.beginPath(); ctx.arc(fm.P[i][0], fm.P[i][1], 1.8, 0, 7); ctx.fill(); }
      ctx.strokeStyle = "#ff4f00"; ctx.lineWidth = 1; for (const [x1, y1, x2, y2] of fm.rois) ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.strokeStyle = "#00d8ff"; ctx.lineWidth = 2;
      for (const i of [468, 473]) { const [x, y] = fm.P[i]; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + fm.gaze_h * 90, y + fm.gaze_v * 90); ctx.stroke(); }
    }
    live.frame(t, dur, frames, total, fm, pm, heart);
    if (t >= nextSample) {
      nextSample += .5;
      const f = features(t, F, B, blinks, micros, heart);
      samples.push({ t, f });
      onSample?.(t / dur, f, { fm, heart, lastMicro: lastMicro && t - lastMicro[1] < 1.5 ? lastMicro[0] : null });
    } else setBar(t / dur);
    if (frames % 4 === 0) await new Promise(r => setTimeout(r, 0));
  }
  URL.revokeObjectURL(v.src);
  setStat("تحليل الصوت…");
  live.step("يحلل الصوت: طبقة الصوت، التوقفات، ومتى بدأ الكلام…");
  const audio = await audioDone();
  for (const smp of samples) Object.assign(smp.f, voiceAt(audio, smp.t));
  if (audio.fr) {
    live.add(dur, "تم استخراج الصوت وتحليله");
    if (audio.latency != null) live.add(audio.latency, `بدأ الكلام بعد ${audio.latency.toFixed(1)} ثانية`);
    const p = audio.fr.filter(f => f.p).map(f => f.p).sort((a, b) => a - b);
    if (p.length >= 5) live.add(dur, `متوسط طبقة الصوت ${Math.round(p[p.length >> 1])} هرتز`);
  } else live.add(dur, audio.err === "silent" ? "الصوت موجود لكنه منخفض جداً: لم يُلتقط كلام. قرّب الجوال أو ارفع صوتك"
    : audio.err === "empty" ? "لا يوجد مسار صوت في هذا الفيديو، تم تحليل الصورة فقط"
    : "تعذّر قراءة الصوت من هذا الفيديو على هذا المتصفح، تم تحليل الصورة فقط", true);
  live.step(`انتهى تحليل ${title}.`);
  const emo = Object.entries(emoCount).filter(([k]) => k !== "neutral").sort((a, b) => b[1] - a[1]).slice(0, 2).map(([k]) => k);
  // notable moments of this clip, oldest first, repeats within 2 s merged
  const events = [];
  for (const [t, txt, hot] of [...live.items].sort((a, b) => a[0] - b[0])) {
    if (!hot && !/بدأ الكلام|الانفعال:|خرج من الإطار/.test(txt)) continue;
    const last = events.findLast ? events.findLast(e => e[1] === txt) : [...events].reverse().find(e => e[1] === txt);
    if (last && t - last[0] < 2) continue;
    events.push([+t.toFixed(1), txt]);
  }
  return { events: events.slice(0, 25), samples, dur, faceRatio: frames ? faceFrames / frames : 0, blinks: blinks.length, micro: micros.length, hr: heart.q >= .25 ? heart.bpm : null, latency: audio.latency ?? null, hasAudio: !!audio.fr, emo };
}

// ---------- flows
async function runBaseline(file, tap, pre) {
  if (busy || !file) { tap && tap.stop(); return; } busy = true; lock(true);
  try {
    setBig(null);
    const r = await analyse(file, (p, f, x) => { setBar(p); setStat(`خط الأساس: ${Math.round(p * 100)}٪${x.fm ? "" : " · لا يوجد وجه"}`); }, "خط الأساس", tap, pre);
    if (r.faceRatio < .5) throw new Error("face");
    const mean_ = {}, std_ = {};
    for (const k in FEATURES) {
      const vals = r.samples.map(s => s.f[k]).filter(v => v != null);
      if (vals.length >= 5) { mean_[k] = mean(vals); std_[k] = Math.max(std(vals), FEATURES[k][2]); }
    }
    state.baseline = { mean: mean_, std: std_, dur: r.dur, hr: r.hr, latency: r.latency, blinks: r.blinks, hasAudio: r.hasAudio };
    state.questions = [];
    setStat("خط الأساس جاهز. سجّل السؤال الأول."); setBar(1);
    render();
  } catch (e) { fail(e); }
  busy = false; lock(false);
}

async function runQuestion(file, tap, pre) {
  if (busy || !file || !state.baseline) { tap && tap.stop(); return; } busy = true; lock(true);
  const n = state.questions.length + 1, text = $("qText").value.trim();
  try {
    let ema = null;
    const r = await analyse(file, (p, f, x) => {
      const { raw } = score(f, state.baseline); ema = ema == null ? raw : ema + .2 * (raw - ema);
      setBar(p); setBig(ema);
      setStat(`س${n}: ${Math.round(p * 100)}٪` + (x.heart.bpm && x.heart.q >= .25 ? ` · نبض ${Math.round(x.heart.bpm)}` : "") + (x.fm ? ` · ${EMO_AR[x.fm.emotion]}` : " · لا يوجد وجه") + (x.lastMicro ? ` · تعبير دقيق: ${EMO_AR[x.lastMicro]}` : ""));
    }, `السؤال ${n}`, tap, pre);
    if (r.faceRatio < .3) throw new Error("face");
    ema = null;
    const series = [], drv = {};
    for (const s of r.samples) {
      const { raw, c } = score(s.f, state.baseline);
      ema = ema == null ? raw : ema + .2 * (raw - ema);
      series.push([+s.t.toFixed(1), +ema.toFixed(1)]);
      for (const k in c) drv[k] = (drv[k] || 0) + c[k][1] * FEATURES[k][0];
    }
    const vals = series.map(x => x[1]);
    const drivers = Object.entries(drv).filter(([, v]) => v / Math.max(1, series.length) > .05).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k]) => k);
    const feat = {};
    for (const k in FEATURES) { const v = r.samples.map(x => x.f[k]).filter(x => x != null); if (v.length) feat[k] = mean(v); }
    state.questions.push({ n, text, feat, events: r.events, dur: r.dur, mean: mean(vals), peak: Math.max(0, ...vals), series, drivers, hr: r.hr, latency: r.latency, micro: r.micro, emo: r.emo, blinkRate: r.dur > 8 ? r.blinks * 60 / r.dur : null });
    $("qText").value = "";
    setBig(mean(vals)); setStat(`س${n}: ${level(mean(vals))[0]}`); setBar(1);
    render();
    $("res").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  } catch (e) { fail(e); }
  busy = false; lock(false);
}

function fail(e) {
  console.error(e);
  const m = e.message === "face" ? "لم يظهر الوجه بوضوح في معظم الفيديو. أعد التسجيل والوجه داخل الإطار وبإضاءة أمامية."
    : e.message === "short" ? "الفيديو قصير جداً (أقل من 3 ثوانٍ)."
    : e.message === "video" ? "تعذّر فتح هذا الفيديو. جرّب تسجيلاً من كاميرا الجوال مباشرة."
    : "حدث خطأ أثناء التحليل: " + e.message;
  setStat(m); setBar(0);
}
function lock(on) {
  for (const id of ["bBtns", "qBtns"]) $(id).classList.toggle("dis", on || (id === "qBtns" && !state.baseline));
}

// ---------- rendering
function chart(series, dur) {
  const pts = series.map(([t, v]) => `${(100 * t / dur).toFixed(2)},${(100 - Math.min(100, v)).toFixed(2)}`).join(" ");
  return `<svg class="ch" viewBox="0 0 100 100" preserveAspectRatio="none" aria-label="الانحراف عبر زمن الإجابة"><rect y="0" width="100" height="50" fill="#ff4f00" opacity=".07"/><rect y="50" width="100" height="25" fill="#d99400" opacity=".07"/><line x1="0" x2="100" y1="50" y2="50" stroke="currentColor" opacity=".2" vector-effect="non-scaling-stroke"/><line x1="0" x2="100" y1="75" y2="75" stroke="currentColor" opacity=".2" vector-effect="non-scaling-stroke"/><polyline points="${pts}" fill="none" stroke="#ff4f00" stroke-width="2" vector-effect="non-scaling-stroke"/></svg>`;
}
function render() {
  const bl = state.baseline;
  $("bInfo").textContent = bl ? `جاهز: ${Object.keys(bl.mean).length} إشارة من ${Math.round(bl.dur)} ثانية` + (bl.hr ? ` · نبض الراحة ${Math.round(bl.hr)}` : "") + (bl.hasAudio ? "" : " · بدون صوت") + ". تسجيل جديد يستبدله ويمسح الأسئلة." : "";
  $("qHint").textContent = bl ? `السؤال التالي: ${state.questions.length + 1}` : "أكمل خط الأساس أولاً.";
  lock(busy);
  const Q = state.questions;
  $("res").hidden = !Q.length;
  renderSummary();
  $("cmp").innerHTML = Q.map(q => { const [, c] = level(q.mean); return `<div class="row"><span>س${q.n}</span><div class="track"><div class="fill lv-${c}" style="width:${Math.min(100, q.mean)}%"></div><div class="pk" style="inset-inline-start:${Math.min(99.5, q.peak)}%"></div></div><span class="v t-${c}">${Math.round(q.mean)}</span></div>`; }).join("");
  $("qList").innerHTML = Q.map(q => {
    const [lab, c] = level(q.mean);
    const lat = q.latency != null ? q.latency.toFixed(1) + " ث" + (bl.latency != null ? ` (الأساس ${bl.latency.toFixed(1)})` : "") : "—";
    return `<div class="q"><div class="qh"><div><b>س${q.n}</b> ${q.text ? esc(q.text) : '<span class="small">بدون نص</span>'}<div class="small t-${c}">${lab} · ذروة ${Math.round(q.peak)}</div></div><div class="qi t-${c}">${Math.round(q.mean)}</div></div>
    ${chart(q.series, q.dur)}
    ${notesHtml(q, bl)}
    <div class="kv"><div>تأخر بدء الكلام<b>${lat}</b></div><div>النبض<b>${q.hr ? Math.round(q.hr) + (bl.hr ? ` <bdi dir="ltr">(${q.hr - bl.hr >= 0 ? "+" : ""}${Math.round(q.hr - bl.hr)})</bdi>` : "") : "—"}</b></div>
    <div>تعابير دقيقة<b>${q.micro}</b></div><div>الانفعال الغالب<b>${q.emo.length ? q.emo.map(e => EMO_AR[e]).join("، ") : "محايد"}</b></div></div></div>`;
  }).join("");
}

// ---------- plain-language conclusion
const pct = v => Math.round(v * 100) + "٪";
const num = v => String(Math.round(v));
// what changed in one question, against the baseline, in words
function reasons(q, bl) {
  const out = [], f = q.feat || {}, b = bl.mean;
  const has = k => f[k] != null && b[k] != null;
  const more = (k, a, c) => f[k] > b[k] ? a : c;
  const say = {
    gaze_away: () => `أبعد نظره عن الكاميرا ${pct(f.gaze_away)} من الوقت (في الطبيعي ${pct(b.gaze_away)})`,
    blink_rate: () => `${more("blink_rate", "زاد", "قلّ")} رمشه: ${num(f.blink_rate)} في الدقيقة بدل ${num(b.blink_rate)}`,
    lip_press: () => "ضغط شفتيه أكثر من المعتاد",
    brow_tension: () => "شدّ حاجبيه أكثر من المعتاد",
    head_motion: () => more("head_motion", "حرّك رأسه أكثر من المعتاد", "ثبّت رأسه أكثر من المعتاد (تجمّد)"),
    face_energy: () => more("face_energy", "تعابير وجهه تحركت أكثر من المعتاد", "وجهه صار جامداً أكثر من المعتاد"),
    micro_rate: () => `ظهرت عليه تعابير دقيقة سريعة (${q.micro})`,
    smile_asym: () => "ابتسامة غير متماثلة (جانب واحد)",
    masked_smile: () => "ابتسم بدون مشاركة العينين (ابتسامة مصطنعة)",
    self_touch: () => `لمس وجهه بيده ${pct(f.self_touch)} من الوقت`,
    fidget: () => more("fidget", "تململ جسمه أكثر من المعتاد", "جسمه تجمّد أكثر من المعتاد"),
    shoulder_raise: () => "تغيّرت وضعية كتفيه",
    heart_rate: () => `ارتفع نبضه إلى ${num(f.heart_rate)} بدل ${num(b.heart_rate)}`,
    pitch: () => `ارتفعت طبقة صوته إلى ${num(f.pitch)} هرتز بدل ${num(b.pitch)}`,
    pitch_var: () => more("pitch_var", "صوته صار متذبذباً أكثر", "صوته صار رتيباً أكثر"),
    pause_ratio: () => more("pause_ratio", "توقف أكثر أثناء الكلام", "تكلم بدون توقف أكثر من المعتاد"),
  };
  const ref = refLatency(q, bl);
  if (q.latency != null && ref && q.latency - ref.v > 0.8)
    out.push(`تأخر في بدء الكلام ${q.latency.toFixed(1)} ثانية بدل ${ref.v.toFixed(1)} ${ref.from}`);
  for (const k of q.drivers) if (has(k) && say[k]) out.push(say[k]());
  return out.slice(0, 5);
}
// what to compare a question's speech delay with: the baseline, or else the other questions
function refLatency(q, bl) {
  if (bl.latency != null) return { v: bl.latency, from: "في خط الأساس" };
  const o = state.questions.filter(x => x !== q && x.latency != null).map(x => x.latency).sort((a, b) => a - b);
  return o.length >= 2 ? { v: o[o.length >> 1], from: "في باقي الأسئلة" } : null;
}
function conclusion() {
  const Q = state.questions, bl = state.baseline;
  if (!Q.length || !bl) return null;
  const sorted = [...Q].sort((a, b) => b.mean - a.mean), top = sorted[0], low = sorted[sorted.length - 1];
  const name = q => `س${q.n}` + (q.text ? ` (${q.text})` : "");
  const r = { title: "", lines: [], top: null, advice: "" };
  if (top.mean < 25) {
    r.title = Q.length > 1 ? "لا يوجد سؤال بارز" : `س${top.n}: قريب من السلوك الطبيعي`;
    r.lines.push(Q.length > 1 ? "كل الإجابات كانت قريبة من حالته الطبيعية، ولم يظهر توتر مميز عند أي سؤال." : "لم يظهر توتر مميز في هذه الإجابة مقارنةً بخط الأساس.");
  } else if (Q.length >= 3 && low.mean >= 25 && top.mean - low.mean < 10) {
    r.title = "توتر عام في كل الأسئلة";
    r.lines.push("التوتر مرتفع بشكل متشابه في كل الإجابات. غالباً سببه الموقف نفسه (المقابلة، التصوير) وليس سؤالاً معيناً.");
  } else {
    r.top = top;
    r.title = `أكثر سؤال ظهر فيه توتر: ${name(top)}`;
    const second = sorted[1];
    if (second && second.mean >= 25 && top.mean - second.mean < 8) r.lines.push(`ويليه بفارق بسيط ${name(second)}.`);
    if (Q.length > 1) r.lines.push(`مؤشر الانحراف ${Math.round(top.mean)}، مقابل ${Math.round(low.mean)} في أهدأ سؤال.`);
  }
  r.why = r.top ? reasons(r.top, bl) : [];
  // a long pause before answering is worth pointing out even when the overall index is low
  for (const q of Q) {
    const ref = refLatency(q, bl);
    if (q !== r.top && q.latency != null && ref && q.latency - ref.v > 1.2)
      r.lines.push(`ملاحظة: في ${name(q)} تأخر بدء الكلام ${q.latency.toFixed(1)} ثانية مقابل ${ref.v.toFixed(1)} ${ref.from}.`);
  }
  r.advice = r.top ? "ننصح بالتحقق من هذه النقطة بأسئلة تفصيلية أو بأدلة. ارتفاع التوتر يحدث مع الكذب، ويحدث أيضاً مع الخوف والإحراج، فهو ليس دليلاً على الكذب."
    : Q.length < 3 ? "سجّل ثلاثة أسئلة أو أكثر (بينها أسئلة عادية) لتصبح المقارنة أوضح." : "";
  return r;
}
// per-question notes: what changed against normal, then what happened second by second
function notesHtml(q, bl) {
  const why = reasons(q, bl), ev = q.events || [];
  if (!why.length && !ev.length) return '<div class="notes"><p class="small">لم يظهر شيء لافت في هذه الإجابة.</p></div>';
  return '<div class="notes">'
    + (why.length ? `<b>مقارنةً بحالته الطبيعية</b><ul>${why.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : "")
    + (ev.length ? `<b>أثناء الإجابة</b><ol class="tl">${ev.map(([t, x]) => `<li><time>${fmt(t)}</time><span>${esc(x)}</span></li>`).join("")}</ol>` : "")
    + '</div>';
}
function renderSummary() {
  const c = conclusion(), el = $("sum");
  if (!c) { el.innerHTML = ""; return; }
  el.innerHTML = `<h3>${esc(c.title)}</h3>${c.lines.map(l => `<p>${esc(l)}</p>`).join("")}`
    + (c.why.length ? `<p class="small">ما الذي تغيّر:</p><ul>${c.why.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : "")
    + (c.advice ? `<p class="small">${esc(c.advice)}</p>` : "");
}

function reportText() {
  const bl = state.baseline, L = ["تقرير كاشف: التحليل السلوكي", "يقيس الانحراف عن السلوك الطبيعي للشخص (توتر وحمل ذهني)، ولا يقيس الصدق.", ""];
  if (bl) L.push(`خط الأساس: ${Math.round(bl.dur)} ث${bl.hr ? `، نبض ${Math.round(bl.hr)}` : ""}`, "");
  const c = conclusion();
  if (c) { L.push("الخلاصة: " + c.title, ...c.lines, ...c.why.map(w => "  - " + w)); if (c.advice) L.push(c.advice); L.push(""); }
  for (const q of state.questions) {
    L.push(`س${q.n}${q.text ? ": " + q.text : ""}`);
    L.push(`  المتوسط ${Math.round(q.mean)}، الذروة ${Math.round(q.peak)}، ${level(q.mean)[0]}`);
    const why = reasons(q, state.baseline), ev = q.events || [];
    if (why.length) L.push("  مقارنة بالطبيعي:", ...why.map(w => "    - " + w));
    if (ev.length) L.push("  أثناء الإجابة:", ...ev.map(([t, x]) => `    ${fmt(t)} ${x}`));
    if (!why.length && !ev.length) L.push("  لم يظهر شيء لافت.");
    if (q.latency != null) L.push(`  تأخر بدء الكلام: ${q.latency.toFixed(1)} ث`);
    if (q.hr) L.push(`  النبض: ${Math.round(q.hr)}`);
  }
  return L.join("\n");
}

// ---------- events
const pick = (id, fn) => $(id).addEventListener("change", e => { const f = e.target.files[0]; e.target.value = ""; fn(f, f && !busy ? startAudioTap(f) : null); });
// ---------- in-page recorder: camera + microphone, sound taken straight from the mic
const rec = { on: false, facing: "user" };   // facing: "user" = front camera, "environment" = back
function recClose() {
  clearInterval(rec.timer);
  try { rec.stream && rec.stream.getTracks().forEach(t => t.stop()); } catch (e) {}
  try { rec.proc && rec.proc.disconnect(); rec.ac && rec.ac.close(); } catch (e) {}
  Object.assign(rec, { on: false, stream: null, ac: null, proc: null, mr: null });
  $("recV").srcObject = null; $("rec").hidden = true; $("rec").classList.remove("recon");
  $("recGo").textContent = "ابدأ التسجيل"; $("lvlI").style.width = "0";
}
async function recOpen(kind) {
  if (busy || rec.stream) return;
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    setStat("هذا المتصفح لا يدعم التسجيل داخل الصفحة. استخدم زر كاميرا الجوال."); return;
  }
  rec.kind = kind;
  // the audio context must be created inside the tap, or phones keep it silent
  const AC = window.AudioContext || window.webkitAudioContext;
  rec.ac = new AC(); rec.ac.resume && rec.ac.resume();
  $("rec").hidden = false; $("recT").textContent = "0:00";
  $("recH").textContent = kind === "b" ? "تسجيل خط الأساس" : `تسجيل إجابة السؤال ${state.questions.length + 1}`;
  $("recMsg").textContent = "يطلب إذن الكاميرا والمايك…"; $("recGo").disabled = true;
  try {
    rec.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: rec.facing }, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (e) {
    recClose();
    setStat(e && e.name === "NotAllowedError" ? "لم يُسمح بالكاميرا أو المايك. اسمح بهما من إعدادات المتصفح ثم حاول مرة أخرى." : "تعذّر فتح الكاميرا أو المايك: " + (e && e.name || e));
    return;
  }
  showVideo();
  $("recFlip").hidden = false;   // phones do not always report how many cameras they have, so always offer it
  const src = rec.ac.createMediaStreamSource(rec.stream), proc = rec.ac.createScriptProcessor(4096, 1, 1), mute = rec.ac.createGain();
  mute.gain.value = 0; src.connect(proc); proc.connect(mute); mute.connect(rec.ac.destination);
  rec.proc = proc; rec.pcm = [];
  let peak = 0;
  proc.onaudioprocess = e => {
    const d = e.inputBuffer.getChannelData(0);
    let q = 0; for (let i = 0; i < d.length; i++) q += d[i] * d[i];
    peak = Math.max(peak * .85, Math.sqrt(q / d.length));
    $("lvlI").style.width = Math.min(100, peak * 600).toFixed(0) + "%";
    if (rec.on) rec.pcm.push(new Float32Array(d));
  };
  const hasMic = rec.stream.getAudioTracks().length > 0;
  $("recMsg").textContent = (hasMic ? "تكلّم وتأكد أن شريط الصوت يتحرك. " : "لم يُعثر على مايك: سيُحلَّل الفيديو بدون صوت. ")
    + (kind === "b" ? "اضغط ابدأ، ثم اطرح أسئلة عادية لمدة 30 إلى 45 ثانية." : "اضغط ابدأ ثم اطرح السؤال مباشرة، وأوقف بعد الإجابة.");
  $("recGo").disabled = false;
}
function showVideo() {
  $("recV").srcObject = rec.stream;
  const s = rec.stream.getVideoTracks()[0]?.getSettings?.() || {};
  rec.facing = s.facingMode === "environment" ? "environment" : s.facingMode === "user" ? "user" : rec.facing;
  $("recV").classList.toggle("mirror", rec.facing === "user");   // mirror only the selfie view
  $("recFlip").textContent = rec.facing === "user" ? "الكاميرا الخلفية" : "الكاميرا الأمامية";
}
// switch front/back before recording; the microphone keeps running
async function recFlip() {
  if (!rec.stream || rec.on) return;
  const want = rec.facing === "user" ? "environment" : "user";
  $("recFlip").disabled = $("recGo").disabled = true;
  rec.stream.getVideoTracks().forEach(t => t.stop());
  let v = null;
  for (const fm of [{ exact: want }, { ideal: want }]) {
    try { v = await navigator.mediaDevices.getUserMedia({ video: { facingMode: fm, width: { ideal: 640 }, height: { ideal: 480 } } }); break; } catch (e) {}
  }
  if (!v) {   // could not switch: reopen the camera that was in use
    try { v = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: rec.facing } } }); } catch (e) {}
    $("recMsg").textContent = "تعذّر تبديل الكاميرا على هذا الجوال.";
  } else rec.facing = want;
  if (!rec.stream) { v && v.getTracks().forEach(t => t.stop()); return; }   // closed meanwhile
  rec.stream = new MediaStream([...(v ? v.getVideoTracks() : []), ...rec.stream.getAudioTracks()]);
  showVideo();
  $("recFlip").disabled = $("recGo").disabled = false;
}
function recToggle() {
  if (!rec.stream) return;
  rec.ac.resume && rec.ac.resume();
  if (!rec.on) {
    const type = ["video/mp4", "video/webm;codecs=vp8,opus", "video/webm"].find(t => MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(t)) || "";
    try { rec.mr = new MediaRecorder(rec.stream, type ? { mimeType: type, videoBitsPerSecond: 2500000 } : {}); }
    catch (e) { rec.mr = new MediaRecorder(rec.stream); }
    rec.chunks = []; rec.pcm = [];
    rec.mr.ondataavailable = e => { if (e.data && e.data.size) rec.chunks.push(e.data); };
    rec.mr.start(1000); rec.on = true; rec.t0 = performance.now();
    $("rec").classList.add("recon"); $("recGo").textContent = "إيقاف وتحليل"; $("recFlip").hidden = true;
    rec.timer = setInterval(() => { $("recT").textContent = fmt((performance.now() - rec.t0) / 1000); }, 250);
    return;
  }
  if ((performance.now() - rec.t0) / 1000 < 4) { $("recMsg").textContent = "سجّل 4 ثوانٍ على الأقل."; return; }
  rec.on = false;
  const mr = rec.mr, kind = rec.kind, sr = rec.ac.sampleRate, pcm = rec.pcm;
  mr.onstop = () => {
    const mime = mr.mimeType || (rec.chunks[0] && rec.chunks[0].type) || "video/webm";
    const blob = new Blob(rec.chunks, { type: mime });
    const file = new File([blob], "kashif." + (mime.includes("mp4") ? "mp4" : "webm"), { type: mime });
    const n = pcm.reduce((a, c) => a + c.length, 0), x = new Float32Array(n); let o = 0;
    for (const c of pcm) { x.set(c, o); o += c.length; }
    const pre = n > sr ? { x, sr } : null;
    recClose();
    (kind === "b" ? runBaseline : runQuestion)(file, null, pre);
  };
  mr.stop();
}
$("bRec").addEventListener("click", () => recOpen("b"));
$("qRec").addEventListener("click", () => recOpen("q"));
$("recGo").addEventListener("click", recToggle);
$("recFlip").addEventListener("click", recFlip);
$("recX").addEventListener("click", () => { if (rec.mr && rec.on) { rec.mr.onstop = null; try { rec.mr.stop(); } catch (e) {} } recClose(); });
pick("bCam", runBaseline); pick("bFile", runBaseline); pick("qCam", runQuestion); pick("qFile", runQuestion);
$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(reportText()); $("copyMsg").textContent = "تم نسخ التقرير."; }
  catch (e) { $("copyMsg").textContent = "تعذّر النسخ في هذا المتصفح."; }
});
$("reset").addEventListener("click", () => { state = { baseline: null, questions: [] }; setBig(null); setBar(0); setStat("ابدأ بتسجيل خط الأساس"); render(); });

// keep results if the page reloads
const hot = window.claude?.hot;
hot?.snapshot?.(() => state);
const start = d => { if (d && d.baseline) { state = d; setStat("تم استرجاع الجلسة."); } render(); };
hot?.ready ? hot.ready(start) : start(hot?.data);
window.__kashif = { analyse, runBaseline, runQuestion, render, get state() { return state; } };
}
