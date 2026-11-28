// 3D view for the CubeSat attitude sim.
// All the physics, sensors, EKF and controllers run in Python (visualize.py).
// This file just asks Python to step the sim and draws whatever comes back.
//
// Quaternion convention: Python's q = [q0, q1, q2, q3] maps inertial vectors
// into the body frame. For three.js, an object's quaternion rotates the
// object's local (body) axes into the world (inertial) frame, which is the
// same rotation written the other way around, so it is just (q1, q2, q3, q0).

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const DT = 0.1;                 // sim step [s], must match the Python env
const HISTORY_SECONDS = 60;
const css = getComputedStyle(document.documentElement);
const color = (name) => new THREE.Color(css.getPropertyValue(name).trim());

// ------------------------------------------------------------------ scene
const view = document.getElementById("view");
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
view.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = color("--bg");
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 200);
camera.up.set(0, 0, 1);         // inertial Z is "up" on screen
camera.position.set(3.9, -4.6, 2.7);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.minDistance = 1.5;
controls.maxDistance = 12;

scene.add(new THREE.AmbientLight(0xffffff, 0.55));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(4, -2, 5);
scene.add(sun);

// Star field
{
  const n = 1500, pts = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const v = new THREE.Vector3().randomDirection().multiplyScalar(40 + Math.random() * 40);
    pts.set([v.x, v.y, v.z], i * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pts, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({ color: 0x9aa6c0, size: 0.12 })));
}

function textSprite(text, colorHex, scale = 0.35) {
  const c = document.createElement("canvas");
  c.width = 256; c.height = 64;
  const ctx = c.getContext("2d");
  ctx.font = "600 30px system-ui, sans-serif";
  ctx.fillStyle = colorHex;
  ctx.fillText(text, 6, 42);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
  s.scale.set(scale * 4, scale, 1);
  return s;
}

function axisArrows(length, opacity = 1, dashed = false) {
  const group = new THREE.Group();
  const dirs = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const cols = [color("--x"), color("--y"), color("--z")];
  dirs.forEach((d, i) => {
    const pts = [new THREE.Vector3(), new THREE.Vector3(...d).multiplyScalar(length)];
    const geom = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = dashed
      ? new THREE.LineDashedMaterial({ color: cols[i], dashSize: 0.06, gapSize: 0.05, transparent: true, opacity })
      : new THREE.LineBasicMaterial({ color: cols[i], transparent: true, opacity });
    const line = new THREE.Line(geom, mat);
    if (dashed) line.computeLineDistances();
    group.add(line);
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.035, 0.1, 12),
      new THREE.MeshBasicMaterial({ color: cols[i], transparent: true, opacity }));
    cone.position.set(...d.map((x) => x * length));
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...d));
    group.add(cone);
  });
  return group;
}

// ---------------------------------------------------------- the CubeSat
// Scaled so 10 cm = 1 unit. Dimensions come from the Python params once
// the first state arrives; these are the defaults (10 x 10 x 11.35 cm).
const sat = new THREE.Group();
scene.add(sat);
const wheels = [];

function buildSat(dims) {
  sat.clear();
  const [sx, sy, sz] = dims.map((d) => d * 10);
  const metal = new THREE.MeshStandardMaterial({ color: 0xb9c0cc, metalness: 0.8, roughness: 0.35 });

  // Aluminium frame: 4 corner rails along Z plus top and bottom rings
  const r = 0.07;
  for (const [x, y] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(r, r, sz + 0.06), metal);
    rail.position.set(x * (sx / 2 - r / 2), y * (sy / 2 - r / 2), 0);
    sat.add(rail);
  }
  for (const z of [-1, 1]) {
    for (const [w, h, x, y] of [[sx, r, 0, sy / 2 - r / 2], [sx, r, 0, -(sy / 2 - r / 2)],
                                [r, sy, sx / 2 - r / 2, 0], [r, sy, -(sx / 2 - r / 2), 0]]) {
      const bar = new THREE.Mesh(new THREE.BoxGeometry(w, h, r), metal);
      bar.position.set(x, y, z * (sz / 2 - r / 2));
      sat.add(bar);
    }
  }

  // Solar panels on the four side faces (see-through so the wheels show)
  const tex = solarTexture();
  const panelMat = new THREE.MeshStandardMaterial({ map: tex, transparent: true, opacity: 0.55,
    side: THREE.DoubleSide, metalness: 0.3, roughness: 0.4 });
  // Each panel: local x -> t1 (across the face), local y -> Z (up the long side),
  // local z -> outward normal (t1 x Z).
  const Z = new THREE.Vector3(0, 0, 1);
  const faces = [
    { n: [1, 0, 0], t1: [0, 1, 0], w: sy, d: sx },
    { n: [-1, 0, 0], t1: [0, -1, 0], w: sy, d: sx },
    { n: [0, 1, 0], t1: [-1, 0, 0], w: sx, d: sy },
    { n: [0, -1, 0], t1: [1, 0, 0], w: sx, d: sy },
  ];
  for (const f of faces) {
    const p = new THREE.Mesh(new THREE.PlaneGeometry(f.w * 0.9, sz * 0.9), panelMat);
    const n = new THREE.Vector3(...f.n);
    p.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(new THREE.Vector3(...f.t1), Z, n));
    p.position.copy(n).multiplyScalar(f.d / 2);
    sat.add(p);
  }
  // Top face: a little antenna patch so you can tell +Z apart
  const top = new THREE.Mesh(new THREE.PlaneGeometry(sx * 0.5, sy * 0.5),
    new THREE.MeshStandardMaterial({ color: 0xd4a640, metalness: 0.9, roughness: 0.3 }));
  top.position.z = sz / 2 + 0.001;
  sat.add(top);

  // Three reaction wheels, one per body axis, colored like the axis
  wheels.length = 0;
  const wheelInfo = [
    { axis: new THREE.Vector3(1, 0, 0), pos: [0.22, -0.12, -0.15], col: color("--x") },
    { axis: new THREE.Vector3(0, 1, 0), pos: [-0.12, 0.22, -0.15], col: color("--y") },
    { axis: new THREE.Vector3(0, 0, 1), pos: [-0.05, -0.05, 0.25], col: color("--z") },
  ];
  for (const w of wheelInfo) {
    const holder = new THREE.Group();          // orients the wheel's spin axis
    holder.position.set(...w.pos);
    holder.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), w.axis);
    const spinner = new THREE.Group();         // rotates about local Y
    const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, 0.06, 32),
      new THREE.MeshStandardMaterial({ color: w.col, metalness: 0.5, roughness: 0.4 }));
    const mark = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.065, 0.04),
      new THREE.MeshBasicMaterial({ color: 0xffffff }));
    spinner.add(disc, mark);
    holder.add(spinner);
    sat.add(holder);
    wheels.push({ spinner, angle: 0 });
  }

  const axes = axisArrows(1.15);
  sat.add(axes);
  sat.add(torqueArrow);
}

function solarTexture() {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 128;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#13235a";
  ctx.fillRect(0, 0, 128, 128);
  ctx.strokeStyle = "#5a76c8";
  ctx.lineWidth = 2;
  for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) ctx.strokeRect(6 + i * 60, 6 + j * 60, 56, 56);
  ctx.strokeStyle = "#2b3f86";
  ctx.lineWidth = 1;
  for (let k = 14; k < 128; k += 8) { ctx.beginPath(); ctx.moveTo(k, 6); ctx.lineTo(k, 122); ctx.stroke(); }
  return new THREE.CanvasTexture(c);
}

// Torque the wheels apply to the body, drawn in the body frame
const torqueArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.01,
  color("--torque"), 0.08, 0.05);

// EKF estimate: dashed outline box + thin axes at the estimated attitude
const ekfGhost = new THREE.Group();
scene.add(ekfGhost);
// Target attitude: dashed axes
const targetAxes = axisArrows(1.5, 0.75, true);
scene.add(targetAxes);

function buildGhost(dims) {
  ekfGhost.clear();
  const [sx, sy, sz] = dims.map((d) => d * 10 * 1.04);
  const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(sx, sy, sz));
  const box = new THREE.LineSegments(edges,
    new THREE.LineDashedMaterial({ color: color("--ekf"), dashSize: 0.05, gapSize: 0.04 }));
  box.computeLineDistances();
  ekfGhost.add(box, axisArrows(0.9, 0.6));
}

// Inertial reference directions used by the accelerometer and magnetometer
// (values copied from adcs/sensors.py)
{
  const origin = new THREE.Vector3(1.9, 1.7, -1.4);
  const g = new THREE.Vector3(0, 0, 1);
  const m = new THREE.Vector3(0.5, 0, 0.866).normalize();
  scene.add(new THREE.ArrowHelper(g, origin, 0.8, 0x9aa6c0, 0.1, 0.06));
  scene.add(new THREE.ArrowHelper(m, origin, 0.8, 0xc9a0ff, 0.1, 0.06));
  const l1 = textSprite("g ref", "#9aa6c0", 0.18); l1.position.copy(origin).addScaledVector(g, 0.95);
  const l2 = textSprite("B ref", "#c9a0ff", 0.18); l2.position.copy(origin).addScaledVector(m, 0.95).add(new THREE.Vector3(0.25, 0, 0));
  scene.add(l1, l2);
}

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();

// --------------------------------------------------------- talking to Python
let state = null;
let built = false;
let inFlight = false;
let speed = 1;
let stepDebt = 0;
const history = [];   // {t, err, est, h:[3]}

const statusEl = document.getElementById("status");
function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.classList.toggle("hidden", !msg);
  statusEl.classList.toggle("error", isError);
}

async function stepSim(n) {
  inFlight = true;
  try {
    const res = await fetch(`/api/step?n=${n}`);
    applyState(await res.json());
    setStatus("");
  } catch (e) {
    setStatus("Lost connection to the Python sim. Is visualize.py still running?", true);
  } finally {
    inFlight = false;
  }
}

async function command(cmd) {
  const res = await fetch("/api/command", { method: "POST", body: JSON.stringify(cmd) });
  const data = await res.json();
  if (!data.error) applyState(data);
  return data;
}

const toThree = (q) => new THREE.Quaternion(q[1], q[2], q[3], q[0]);

function applyState(s) {
  if (!built) {
    buildSat(s.dims);
    buildGhost(s.dims);
    built = true;
    document.querySelectorAll("#controller button").forEach((b) => {
      b.disabled = !s.controllers.includes(b.dataset.value);
      if (b.disabled) b.title = "No trained model found in results/";
    });
  }
  if (state && s.t < state.t) history.length = 0;   // sim was reset
  state = s;
  const points = s.trace && s.trace.length ? s.trace : [[s.t, s.err_deg, s.est_err_deg, ...s.h_frac]];
  for (const [t, err, est, hx, hy, hz] of points) history.push({ t, err, est, h: [hx, hy, hz] });
  while (history.length && history[0].t < s.t - HISTORY_SECONDS) history.shift();

  sat.quaternion.copy(toThree(s.q_true));
  ekfGhost.quaternion.copy(toThree(s.q_est));
  targetAxes.quaternion.copy(toThree(s.q_target));

  const u = new THREE.Vector3(...s.u_frac);
  const mag = u.length();
  torqueArrow.visible = mag > 0.02;
  if (torqueArrow.visible) {
    torqueArrow.setDirection(u.clone().normalize());
    torqueArrow.setLength(0.25 + 0.9 * Math.min(mag, 1.5), 0.1, 0.07);
  }
  updateReadouts(s);
  setActive("controller", s.controller);
}

// ---------------------------------------------------------------- panel UI
const fmt = (x, d = 2) => (Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(d));
function updateReadouts(s) {
  document.getElementById("r-t").textContent = `${s.t.toFixed(1)} s`;
  document.getElementById("r-err").textContent = `${fmt(s.err_deg)}°`;
  document.getElementById("r-est").textContent = `${fmt(s.est_err_deg)}°`;
  const w = Math.hypot(...s.w) * 180 / Math.PI;
  document.getElementById("r-w").textContent = `${fmt(w)}°/s`;
  const b = (arr) => arr.map((x) => x.toFixed(2)).join(", ");
  document.getElementById("r-bias").textContent = `[${b(s.bias_true_dps)}] vs [${b(s.bias_est_dps)}]`;
}

function setActive(groupId, value) {
  document.querySelectorAll(`#${groupId} button`).forEach((b) =>
    b.classList.toggle("active", b.dataset.value === String(value)));
}

document.querySelectorAll("#controller button").forEach((b) =>
  b.addEventListener("click", () => command({ action: "controller", value: b.dataset.value })));
document.querySelectorAll("#speed button").forEach((b) =>
  b.addEventListener("click", () => { speed = Number(b.dataset.value); setActive("speed", speed); }));
setActive("speed", speed);

document.getElementById("kick").onclick = () => command({ action: "kick" });
document.getElementById("corrupt").onclick = () => command({ action: "corrupt_ekf" });
document.getElementById("reset").onclick = () => command({ action: "reset" });
document.getElementById("target-random").onclick = () => command({ action: "target_random" });
document.getElementById("show-ekf").onchange = (e) => { ekfGhost.visible = e.target.checked; };
document.getElementById("show-target").onchange = (e) => { targetAxes.visible = e.target.checked; };

const angleInputs = ["roll", "pitch", "yaw"].map((id) => document.getElementById(id));
let targetTimer = null;
for (const input of angleInputs) {
  input.addEventListener("input", () => {
    input.nextElementSibling.textContent = `${input.value}°`;
    clearTimeout(targetTimer);    // wait until the slider stops moving
    targetTimer = setTimeout(() => command({ action: "target_euler",
      roll: +angleInputs[0].value, pitch: +angleInputs[1].value, yaw: +angleInputs[2].value }), 150);
  });
}
const dist = document.getElementById("dist");
dist.addEventListener("input", () => { dist.nextElementSibling.textContent = `${dist.value}×`; });
dist.addEventListener("change", () => command({ action: "disturbance", value: +dist.value }));

// ------------------------------------------------------------------- plots
function setupCanvas(c) {
  const ratio = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = Number(c.getAttribute("height"));
  if (c.width !== Math.round(w * ratio)) {
    c.width = Math.round(w * ratio);
    c.height = Math.round(h * ratio);
    c.style.height = `${h}px`;
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawPlot(canvasId, series, yMap, gridLines) {
  const { ctx, w, h } = setupCanvas(document.getElementById(canvasId));
  if (!history.length) return;
  const t1 = history[history.length - 1].t, t0 = t1 - HISTORY_SECONDS;
  const pad = { l: 30, r: 6, t: 6, b: 6 };
  const x = (t) => pad.l + (t - t0) / HISTORY_SECONDS * (w - pad.l - pad.r);
  const y = (v) => pad.t + yMap(v) * (h - pad.t - pad.b);
  ctx.font = "10px system-ui"; ctx.fillStyle = "#8a96b0"; ctx.strokeStyle = "#24304a"; ctx.lineWidth = 1;
  for (const [v, label] of gridLines) {
    ctx.beginPath(); ctx.moveTo(pad.l, y(v)); ctx.lineTo(w - pad.r, y(v)); ctx.stroke();
    ctx.fillText(label, 2, y(v) + 3);
  }
  for (const { get, col } of series) {
    ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.beginPath();
    history.forEach((p, i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, x(p.t), y(get(p))));
    ctx.stroke();
  }
}

const logMap = (v) => {   // 180 deg at top, 0.01 deg at bottom
  const lo = Math.log10(0.01), hi = Math.log10(180);
  return 1 - (Math.log10(Math.max(v, 0.01)) - lo) / (hi - lo);
};
const pctMap = (v) => 0.5 - v / 2;   // +100% top, -100% bottom
const cssVar = (n) => css.getPropertyValue(n).trim();

function drawPlots() {
  drawPlot("plot-err", [
    { get: (p) => p.est, col: cssVar("--ekf") },
    { get: (p) => p.err, col: cssVar("--accent") },
  ], logMap, [[100, "100°"], [10, "10°"], [1, "1°"], [0.1, "0.1°"]]);
  drawPlot("plot-h", [0, 1, 2].map((i) => ({ get: (p) => p.h[i], col: cssVar(["--x", "--y", "--z"][i]) })),
    pctMap, [[1, "100"], [0, "0"], [-1, "-100"]]);
}

// --------------------------------------------------------------- main loop
const WHEEL_VISUAL_RATE = 25;   // rad/s drawn at full wheel momentum (real wheels are faster)
let last = performance.now();
function frame(now) {
  const dtFrame = Math.min((now - last) / 1000, 0.1);
  last = now;

  stepDebt += dtFrame * speed;
  const n = Math.min(Math.floor(stepDebt / DT), 50);
  if (!inFlight && (n > 0 || !state)) {
    stepDebt -= n * DT;
    stepSim(n);
  }
  if (speed === 0) stepDebt = 0;

  // Wheel momentum h = J * wheel speed, so spin rate is proportional to h
  if (state && speed > 0) {
    wheels.forEach((wh, i) => {
      wh.angle += state.h_frac[i] * WHEEL_VISUAL_RATE * dtFrame;
      wh.spinner.rotation.y = wh.angle;
    });
  }
  controls.update();
  renderer.render(scene, camera);
  drawPlots();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
