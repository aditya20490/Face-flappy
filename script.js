import {
  FaceLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

/* ---------- Setup ---------- */
const W = 480, H = 720;
const canvas = document.getElementById("game");
const ctx = canvas.getContext("2d");
canvas.width = W;
canvas.height = H;

const video = document.getElementById("cam");
const dotEl = document.getElementById("dot");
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

async function initCamera() {
  statusEl.textContent = "Loading face model...";
  const fileset = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  landmarker = await FaceLandmarker.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numFaces: 1,
  });

  statusEl.textContent = "Allow camera access...";
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise((res) => (video.onloadeddata = res));
  camReady = true;
  statusEl.textContent = "";
}

function track(now) {
  if (!camReady || video.readyState < 2) return;
  if (video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  const res = landmarker.detectForVideo(video, now);
  if (res.faceLandmarks && res.faceLandmarks.length) {
    const nose = res.faceLandmarks[0][1]; // nose tip
    noseY = nose.y;
    noseX = nose.x;
    faceSeen = true;
    lastSeenAt = now;
    dotEl.style.left = (1 - noseX) * 100 + "%";
    dotEl.style.top = noseY * 100 + "%";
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
let clouds = Array.from({ length: 6 }, () => ({
  x: Math.random() * W,
  y: Math.random() * 300,
  s: 0.6 + Math.random() * 0.9,
}));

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
    w: rand(64, 84),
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

  for (const c of clouds) {
    c.x -= 12 * c.s * dt;
    if (c.x < -100) { c.x = W + 60; c.y = Math.random() * 300; }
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
function drawBackground() {
  const g = ctx.createLinearGradient(0, 0, 0, H);
  g.addColorStop(0, "#4fb6e8");
  g.addColorStop(1, "#b9e8f5");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = "rgba(255,255,255,0.85)";
  for (const c of clouds) {
    ctx.beginPath();
    ctx.arc(c.x, c.y, 22 * c.s, 0, Math.PI * 2);
    ctx.arc(c.x + 25 * c.s, c.y + 5, 28 * c.s, 0, Math.PI * 2);
    ctx.arc(c.x + 52 * c.s, c.y, 20 * c.s, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawPipe(p) {
  const c = pipeCenter(p);
  const top = c - p.gap / 2;
  const bot = c + p.gap / 2;
  const color = p.moving ? ["#c0392b", "#e74c3c"] : ["#2e8b2e", "#5fd35f"];

  const grad = ctx.createLinearGradient(p.x, 0, p.x + p.w, 0);
  grad.addColorStop(0, color[0]);
  grad.addColorStop(0.5, color[1]);
  grad.addColorStop(1, color[0]);
  ctx.fillStyle = grad;
  ctx.strokeStyle = "#1b3a1b";
  ctx.lineWidth = 3;

  ctx.fillRect(p.x, 0, p.w, top - 24);
  ctx.strokeRect(p.x, 0, p.w, top - 24);
  ctx.fillRect(p.x - 6, top - 24, p.w + 12, 24);
  ctx.strokeRect(p.x - 6, top - 24, p.w + 12, 24);

  ctx.fillRect(p.x, bot + 24, p.w, H - bot - 24);
  ctx.strokeRect(p.x, bot + 24, p.w, H - bot - 24);
  ctx.fillRect(p.x - 6, bot, p.w + 12, 24);
  ctx.strokeRect(p.x - 6, bot, p.w + 12, 24);
}

function drawBird() {
  ctx.save();
  ctx.translate(bird.x, bird.y);
  ctx.rotate(bird.tilt);

  ctx.fillStyle = "#ffd23f";
  ctx.strokeStyle = "#3a2a00";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.ellipse(0, 0, bird.r + 3, bird.r, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // wing
  ctx.fillStyle = "#f5a623";
  ctx.beginPath();
  ctx.ellipse(-5, 4, 9, 6, -0.3, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // eye
  ctx.fillStyle = "#fff";
  ctx.beginPath();
  ctx.arc(8, -6, 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "#000";
  ctx.beginPath();
  ctx.arc(10, -6, 2.5, 0, Math.PI * 2);
  ctx.fill();

  // beak
  ctx.fillStyle = "#ff6b35";
  ctx.beginPath();
  ctx.moveTo(14, 0);
  ctx.lineTo(26, 3);
  ctx.lineTo(14, 8);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.restore();
}

function drawText(txt, y, size = 28, color = "#fff") {
  ctx.font = `bold ${size}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.lineWidth = 6;
  ctx.strokeStyle = "rgba(0,0,0,0.6)";
  ctx.strokeText(txt, W / 2, y);
  ctx.fillStyle = color;
  ctx.fillText(txt, W / 2, y);
}

function draw() {
  drawBackground();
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
document.getElementById("playBtn").addEventListener("click", async () => {
  try {
    if (!camReady) await initCamera();
  } catch (e) {
    console.error(e);
    statusEl.textContent = "Camera/model failed: " + (e.message || e);
    return;
  }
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
