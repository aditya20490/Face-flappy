/* ---------- Face library loader (with fallback CDN) ---------- */
const VISION_VER = "0.10.14";
const CDNS = [
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VISION_VER}`,
  `https://unpkg.com/@mediapipe/tasks-vision@${VISION_VER}`,
];
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
let FaceLandmarker = null, FilesetResolver = null, cdnBase = CDNS[0];

async function loadVision() {
  if (FaceLandmarker) return;
  let lastErr;
  for (const base of CDNS) {
    try {
      const m = await import(`${base}/vision_bundle.mjs`);
      FaceLandmarker = m.FaceLandmarker;
      FilesetResolver = m.FilesetResolver;
      cdnBase = base;
      return;
    } catch (e) {
      lastErr = e;
      console.warn("CDN failed", base, e);
    }
  }
  throw new Error("Could not load face library. Check internet. " + (lastErr && lastErr.message ? lastErr.message : ""));
}

/* ---------- Setup ---------- */
const H = 720;          // logical height, width adapts to the screen
let W = 480;            // logical width (set in resize)
let scale = 1;          // logical -> real pixels
const canvas = document.getElementById("game");
const ctx = canvas.getContext("2d");

const video = document.getElementById("cam");
const warnEl = document.getElementById("warn");
const menuEl = document.getElementById("menu");
const overEl = document.getElementById("over");
const statusEl = document.getElementById("status");
const sensEl = document.getElementById("sens");
const sensValEl = document.getElementById("sensVal");

/* ---------- Modes ---------- */
const MODES = {
  easy: {
    speed: 170, ramp: 2, maxRamp: 40,
    gapMin: 240, gapMax: 290,
    spaceMin: 340, spaceMax: 460,
    minJump: 90, smooth: 0.28, movingChance: 0,
  },
  hard: {
    speed: 240, ramp: 4, maxRamp: 90,
    gapMin: 175, gapMax: 215,
    spaceMin: 280, spaceMax: 380,
    minJump: 150, smooth: 0.4, movingChance: 0.15,
  },
  extreme: {
    speed: 310, ramp: 6, maxRamp: 140,
    gapMin: 140, gapMax: 170,
    spaceMin: 230, spaceMax: 320,
    minJump: 220, smooth: 0.55, movingChance: 0.7,
  },
};

let modeKey = localStorage.getItem("ff_mode") || "easy";
const modeBtns = document.querySelectorAll(".mode");
function selectMode(k) {
  modeKey = k;
  localStorage.setItem("ff_mode", k);
  modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === k));
}
modeBtns.forEach((b) => b.addEventListener("click", () => selectMode(b.dataset.mode)));
selectMode(modeKey);

let sensitivity = parseFloat(localStorage.getItem("ff_sens") || "1");
sensEl.value = sensitivity;
sensValEl.textContent = sensitivity.toFixed(1);
sensEl.addEventListener("input", () => {
  sensitivity = parseFloat(sensEl.value);
  sensValEl.textContent = sensitivity.toFixed(1);
  localStorage.setItem("ff_sens", sensitivity);
});

/* ---------- Face tracking ---------- */
let landmarker = null;
let camReady = false;
let lastVideoTime = -1;
let noseY = 0.5;
let noseX = 0.5;
let faceSeen = false;
let lastSeenAt = 0;

let usingGPU = true;
function makeLandmarker(fileset, delegate) {
  return FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: "VIDEO",
    numFaces: 1,
  });
}

async function initCamera() {
  statusEl.textContent = "Loading face library...";
  await loadVision();

  statusEl.textContent = "Loading face model...";
  const fileset = await FilesetResolver.forVisionTasks(`${cdnBase}/wasm`);
  try {
    landmarker = await makeLandmarker(fileset, "GPU");
    usingGPU = true;
  } catch (e) {
    console.warn("GPU failed, switching to CPU", e);
    landmarker = await makeLandmarker(fileset, "CPU");
    usingGPU = false;
  }

  statusEl.textContent = "Allow camera access...";
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("Camera not available here. Open the https link in Chrome.");
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  const loaded = new Promise((res) => {
    if (video.readyState >= 2) res();
    else video.onloadeddata = () => res();
  });
  try { await video.play(); } catch (e) { console.warn("play()", e); }
  await loaded;
  camReady = true;
  statusEl.textContent = "";
}

function track(now) {
  if (!camReady || video.readyState < 2) return;
  if (video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  let res;
  try {
    res = landmarker.detectForVideo(video, now);
  } catch (e) {
    console.warn("detect failed", e);
    if (usingGPU) {
      usingGPU = false;
      const lm = landmarker;
      landmarker = null;
      camReady = false;
      FilesetResolver.forVisionTasks(`${cdnBase}/wasm`)
        .then((fs) => makeLandmarker(fs, "CPU"))
        .then((n) => { landmarker = n; camReady = true; })
        .catch((err) => { statusEl.textContent = "Face tracking failed: " + err.message; });
      try { lm.close(); } catch (_) {}
    }
    return;
  }
  if (res.faceLandmarks && res.faceLandmarks.length) {
    const nose = res.faceLandmarks[0][1]; // nose tip
    noseY = nose.y;
    noseX = nose.x;
    faceSeen = true;
    lastSeenAt = now;
  } else if (now - lastSeenAt > 400) {
    faceSeen = false;
  }
}

/* ---------- Game state ---------- */
let state = "menu"; // menu | loading | calibrating | getready | playing | over
let stateTime = 0;
let neutral = 0.5;
let calSamples = [];

const bird = { x: 120, y: H / 2, r: 18, prevY: H / 2, tilt: 0 };
let pipes = [];
let score = 0;
let gameTime = 0;
let sinceSpawn = 0;
let nextSpacing = 300;
let recentGaps = [];
let cfg = MODES.easy;

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = window.innerWidth, ch = window.innerHeight;
  canvas.width = Math.round(cw * dpr);
  canvas.height = Math.round(ch * dpr);
  W = (cw / ch) * H;
  scale = canvas.height / H;
  bird.x = Math.max(70, W * 0.2);
}
window.addEventListener("resize", resize);
resize();

const rand = (a, b) => a + Math.random() * (b - a);

function resetGame() {
  cfg = MODES[modeKey];
  pipes = [];
  score = 0;
  gameTime = 0;
  recentGaps = [];
  nextSpacing = rand(cfg.spaceMin, cfg.spaceMax);
  sinceSpawn = nextSpacing - 260; // first pipe shows up quickly
  bird.y = H / 2;
  bird.prevY = H / 2;
}

function setState(s) {
  state = s;
  stateTime = 0;
}

/* ---------- Pipe generation (random, no repeats) ---------- */
function spawnPipe() {
  const gap = rand(cfg.gapMin, cfg.gapMax);
  const margin = 70;
  const lo = margin + gap / 2;
  const hi = H - margin - gap / 2;

  let center = rand(lo, hi);
  const last = recentGaps[recentGaps.length - 1];
  const last2 = recentGaps[recentGaps.length - 2];

  // keep trying until the gap is far enough from the previous ones
  for (let i = 0; i < 30; i++) {
    const c = rand(lo, hi);
    const farFromLast = last === undefined || Math.abs(c - last) >= cfg.minJump;
    const farFromLast2 = last2 === undefined || Math.abs(c - last2) >= 60;
    if (farFromLast && farFromLast2) { center = c; break; }
    center = c;
  }
  // if range is too tight, force opposite side
  if (last !== undefined && Math.abs(center - last) < cfg.minJump * 0.6) {
    center = last < H / 2 ? rand(H / 2 + 40, hi) : rand(lo, H / 2 - 40);
  }

  recentGaps.push(center);
  if (recentGaps.length > 3) recentGaps.shift();

  const moving = Math.random() < cfg.movingChance;
  pipes.push({
    x: W + 40,
    w: Math.min(rand(64, 84), W * 0.2),
    base: center,
    gap,
    lo,
    hi,
    moving,
    amp: rand(30, 90),
    freq: rand(1.0, 2.4),
    phase: rand(0, Math.PI * 2),
    scored: false,
  });
}

function pipeCenter(p) {
  if (!p.moving) return p.base;
  const c = p.base + Math.sin(gameTime * p.freq + p.phase) * p.amp;
  return Math.max(p.lo, Math.min(p.hi, c));
}

/* ---------- Update ---------- */
function updateBird(dt) {
  const halfRange = 0.1 / sensitivity; // fraction of camera frame
  const norm = (noseY - neutral) / halfRange; // -1 .. 1
  const target = Math.max(
    bird.r,
    Math.min(H - bird.r, H / 2 + norm * (H / 2 - bird.r))
  );
  const s = state === "playing" ? cfg.smooth : 0.3;
  const k = 1 - Math.pow(1 - s, dt * 60);
  bird.prevY = bird.y;
  bird.y += (target - bird.y) * k;
  const vy = (bird.y - bird.prevY) / Math.max(dt, 0.001);
  const wantTilt = Math.max(-0.6, Math.min(0.9, vy / 900));
  bird.tilt += (wantTilt - bird.tilt) * 0.2;
}

function update(dt, now) {
  stateTime += dt;
  warnEl.classList.toggle("hidden", !(camReady && !faceSeen && state !== "menu" && state !== "over"));

  if (state === "calibrating") {
    bird.y = H / 2;
    if (faceSeen) calSamples.push(noseY);
    if (stateTime >= 2) {
      if (calSamples.length > 10) {
        neutral = calSamples.reduce((a, b) => a + b, 0) / calSamples.length;
        resetGame();
        setState("getready");
      } else {
        stateTime = 0; // no face found yet, keep waiting
        calSamples = [];
      }
    }
  } else if (state === "getready") {
    updateBird(dt);
    if (stateTime >= 3) setState("playing");
  } else if (state === "playing") {
    gameTime += dt;
    updateBird(dt);

    const speed = cfg.speed + Math.min(cfg.maxRamp, score * cfg.ramp);
    sinceSpawn += speed * dt;
    if (sinceSpawn >= nextSpacing) {
      spawnPipe();
      sinceSpawn = 0;
      nextSpacing = rand(cfg.spaceMin, cfg.spaceMax);
    }

    for (const p of pipes) {
      p.x -= speed * dt;
      if (!p.scored && p.x + p.w < bird.x - bird.r) {
        p.scored = true;
        score++;
      }
      // collision
      const bx = bird.r * 0.85;
      if (bird.x + bx > p.x && bird.x - bx < p.x + p.w) {
        const c = pipeCenter(p);
        const top = c - p.gap / 2;
        const bot = c + p.gap / 2;
        if (bird.y - bx < top || bird.y + bx > bot) {
          gameOver();
          break;
        }
      }
    }
    pipes = pipes.filter((p) => p.x + p.w > -20);
  }

}

function gameOver() {
  setState("over");
  const key = "ff_best_" + modeKey;
  const best = Math.max(score, parseInt(localStorage.getItem(key) || "0", 10));
  localStorage.setItem(key, best);
  document.getElementById("finalScore").textContent = score;
  document.getElementById("bestScore").textContent = best;
  document.getElementById("modeName").textContent = modeKey;
  overEl.classList.remove("hidden");
}

/* ---------- Draw ---------- */
// original pixel-art bird, built once on a tiny canvas then scaled up crisp
const SPRITE = [
  "....KK........",
  "...KRRK.......",
  "..KKKBBBBKK...",
  ".KBBBBBBBBBBK.",
  ".KBBBBBBKWPWK.",
  "KTKBBBBBBWWWKG",
  "KTTKLLBBBBBKGG",
  ".KKKLLLBBBBKG.",
  "..KKKLLLLLLK..",
  "....KKKKKKK...",
  ".....O..O.....",
];
const PAL = {
  K: "#14213d", B: "#2f7bf0", L: "#8fc7ff", W: "#f0f8ff", P: "#000000",
  G: "#4a4e5a", T: "#1c4fb0", R: "#ff4f6d", O: "#ff8a3d",
};
const birdImg = document.createElement("canvas");
birdImg.width = 14;
birdImg.height = 11;
{
  const bc = birdImg.getContext("2d");
  SPRITE.forEach((row, y) => {
    [...row].forEach((ch, x) => {
      if (PAL[ch]) { bc.fillStyle = PAL[ch]; bc.fillRect(x, y, 1, 1); }
    });
  });
}

function drawPipe(p) {
  const c = pipeCenter(p);
  const top = c - p.gap / 2;
  const bot = c + p.gap / 2;
  // copper pipes, hot-pink ones are the moving ones
  const col = p.moving ? ["#8e2f5a", "#f0609a"] : ["#b5663a", "#ff9c80"];

  const grad = ctx.createLinearGradient(p.x, 0, p.x + p.w, 0);
  grad.addColorStop(0, col[0]);
  grad.addColorStop(0.45, col[1]);
  grad.addColorStop(1, col[0]);
  ctx.fillStyle = grad;
  ctx.strokeStyle = "#4b3b63";
  ctx.lineWidth = 3;

  const capH = 30;
  const capX = p.x - 7;
  const capW = p.w + 14;

  // top pipe + cap
  ctx.fillRect(p.x, -10, p.w, top - capH + 10);
  ctx.strokeRect(p.x, -10, p.w, top - capH + 10);
  ctx.fillRect(capX, top - capH, capW, capH);
  ctx.strokeRect(capX, top - capH, capW, capH);

  // bottom pipe + cap
  ctx.fillRect(p.x, bot + capH, p.w, H - bot - capH + 10);
  ctx.strokeRect(p.x, bot + capH, p.w, H - bot - capH + 10);
  ctx.fillRect(capX, bot, capW, capH);
  ctx.strokeRect(capX, bot, capW, capH);
}

function drawBird() {
  const px = 3.4; // size of one sprite pixel
  ctx.save();
  ctx.translate(bird.x, bird.y);
  ctx.rotate(bird.tilt);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(birdImg, -7 * px, -5.5 * px, 14 * px, 11 * px);
  ctx.restore();
}

function drawText(txt, y, size = 28, color = "#fff") {
  ctx.font = `bold ${size}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.lineWidth = 6;
  ctx.lineJoin = "round";
  ctx.strokeStyle = "rgba(0,0,0,0.65)";
  ctx.strokeText(txt, W / 2, y);
  ctx.fillStyle = color;
  ctx.fillText(txt, W / 2, y);
}

function draw() {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.setTransform(scale, 0, 0, scale, 0, 0);

  for (const p of pipes) drawPipe(p);
  if (state !== "menu") drawBird();

  if (state === "playing" || state === "getready" || state === "over") {
    drawText(String(score), 70, 52);
  }
  if (state === "calibrating") {
    drawText("Look straight at camera", 300, 26);
    drawText("Calibrating...", 340, 22, "#ffd54f");
  }
  if (state === "getready") {
    drawText(String(Math.max(1, Math.ceil(3 - stateTime))), 320, 80, "#ffd54f");
    drawText("Get ready!", 380, 24);
  }
}

/* ---------- Loop ---------- */
let last = performance.now();
function frame(now) {
  const dt = Math.min((now - last) / 1000, 0.05);
  last = now;
  track(now);
  update(dt, now);
  draw();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

/* ---------- Buttons ---------- */
const playBtn = document.getElementById("playBtn");
playBtn.addEventListener("click", async () => {
  playBtn.disabled = true;
  try {
    if (!camReady) await initCamera();
  } catch (e) {
    console.error(e);
    let msg = e && e.message ? e.message : String(e);
    if (e && e.name === "NotAllowedError") msg = "Camera blocked. Tap the lock icon in the address bar and allow camera, then reload.";
    else if (e && e.name === "NotFoundError") msg = "No camera found on this device.";
    else if (e && e.name === "NotReadableError") msg = "Camera is being used by another app. Close it and try again.";
    statusEl.textContent = "Error: " + msg;
    playBtn.disabled = false;
    return;
  }
  playBtn.disabled = false;
  menuEl.classList.add("hidden");
  calSamples = [];
  setState("calibrating");
});

document.getElementById("retryBtn").addEventListener("click", () => {
  overEl.classList.add("hidden");
  resetGame();
  setState("getready");
});

document.getElementById("menuBtn").addEventListener("click", () => {
  overEl.classList.add("hidden");
  menuEl.classList.remove("hidden");
  pipes = [];
  setState("menu");
});

document.getElementById("fsBtn").addEventListener("click", () => {
  try {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen();
  } catch (e) { console.warn(e); }
});
