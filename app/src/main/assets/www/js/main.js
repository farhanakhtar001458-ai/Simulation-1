import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { MachineBrain } from './brain.js';
import { EarthWorld } from './world.js';
import { BrainHUD } from './hud.js';

const STORAGE_KEY = 'earth_ai_machine_brain_v1';
const SIM_DT = 0.085;

// DOM Elements
const viewportEl = document.getElementById('viewport');
const netCanvas = document.getElementById('net-canvas');
const chartCanvas = document.getElementById('chart-canvas');
const toastEl = document.getElementById('toast');

const statEpisode = document.getElementById('stat-episode');
const statSteps = document.getElementById('stat-steps');
const statReward = document.getElementById('stat-reward');
const statBest = document.getElementById('stat-best');
const statCrystals = document.getElementById('stat-crystals');
const statEpsilon = document.getElementById('stat-epsilon');
const statLoss = document.getElementById('stat-loss');
const energyFill = document.getElementById('energy-fill');
const energyText = document.getElementById('energy-text');
const eventBanner = document.getElementById('event-banner');
const timeLabel = document.getElementById('time-label');

const btnPause = document.getElementById('btn-pause');
const btnRays = document.getElementById('btn-rays');
const btnDayCycle = document.getElementById('btn-daycycle');
const timeSlider = document.getElementById('time-slider');
const speedButtons = document.querySelectorAll('[data-speed]');
const algoSelect = document.getElementById('algo-select');
const camSelect = document.getElementById('cam-select');
const toolSelect = document.getElementById('tool-select');
const btnExplore = document.getElementById('btn-explore');
const btnNewSeed = document.getElementById('btn-new-seed');
const btnResetBrain = document.getElementById('btn-reset-brain');
const btnSaveBrain = document.getElementById('btn-save-brain');
const btnLoadBrain = document.getElementById('btn-load-brain');
const panelToggle = document.getElementById('panel-toggle');
const hudPanel = document.getElementById('hud-panel');

let toastTimer = null;
function showToast(msg, isError = false) {
  toastEl.textContent = msg;
  toastEl.className = `toast visible${isError ? ' error' : ''}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toastEl.className = 'toast';
  }, 2400);
}

// Three.js Setup
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(viewportEl.clientWidth, viewportEl.clientHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
viewportEl.appendChild(renderer.domElement);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  52,
  viewportEl.clientWidth / Math.max(1, viewportEl.clientHeight),
  0.3,
  260
);
camera.position.set(16, 13, 18);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.48;
controls.minDistance = 5;
controls.maxDistance = 95;

// AI Brain, World & HUD
const brain = new MachineBrain('dqn');
const world = new EarthWorld(scene, brain);
const hud = new BrainHUD(netCanvas, chartCanvas);

// Simulation Control State
let simSpeed = 3; // start at 3x so learning is quickly observable!
let paused = false;
let camMode = 'follow'; // 'follow' | 'orbit' | 'top'
let tapTool = 'orbit'; // 'orbit' | 'crystal' | 'hazard'
let accumulator = 0;
let lastFrameTime = performance.now();
let lastHudDraw = 0;

let prevRoverPos = new THREE.Vector3(world.agent.x, world.agent.y, world.agent.z);

// Raycaster for dropping Bio-Crystals or Hazards on Earth terrain
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let pointerDownPos = { x: 0, y: 0 };

renderer.domElement.addEventListener('pointerdown', (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
});

renderer.domElement.addEventListener('pointerup', (e) => {
  if (tapTool === 'orbit') return;
  const moveDist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  if (moveDist > 8) return; // ignore drags

  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObject(world.terrain.terrainMesh, false);
  if (hits.length > 0) {
    const pt = hits[0].point;
    if (tapTool === 'crystal') {
      world.addUserCrystal(pt.x, pt.z);
      showToast('Dropped Bio-Crystal!');
    } else if (tapTool === 'hazard') {
      world.addUserHazard(pt.x, pt.z);
      showToast('Placed Geothermal Hazard!');
    }
  }
});

// Controls Wiring
speedButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    simSpeed = Number(btn.dataset.speed);
    speedButtons.forEach((b) => b.classList.toggle('active', b === btn));
  });
});

btnPause.addEventListener('click', () => {
  paused = !paused;
  btnPause.textContent = paused ? 'Resume' : 'Pause';
  btnPause.classList.toggle('active', paused);
});

btnRays.addEventListener('click', () => {
  world.showRays = !world.showRays;
  btnRays.classList.toggle('active', world.showRays);
});

btnDayCycle.addEventListener('click', () => {
  world.dayCycleEnabled = !world.dayCycleEnabled;
  btnDayCycle.classList.toggle('active', world.dayCycleEnabled);
});

timeSlider.addEventListener('input', () => {
  world.dayCycleEnabled = false;
  btnDayCycle.classList.remove('active');
  world.timeOfDay = Number(timeSlider.value);
});

algoSelect.addEventListener('change', () => {
  brain.setMode(algoSelect.value);
  showToast(`Switched brain to ${algoSelect.value === 'dqn' ? 'Double DQN' : 'Actor-Critic (A2C)'}`);
});

camSelect.addEventListener('change', () => {
  camMode = camSelect.value;
  if (camMode === 'top') {
    camera.position.set(0, 72, 0.01);
    controls.target.set(0, 0, 0);
  } else if (camMode === 'follow') {
    const ry = Math.max(0, world.agent.y);
    controls.target.set(world.agent.x, ry + 0.8, world.agent.z);
    camera.position.set(world.agent.x - 10, ry + 8, world.agent.z - 10);
  }
});

toolSelect.addEventListener('change', () => {
  tapTool = toolSelect.value;
  if (tapTool !== 'orbit') {
    showToast(`Tap terrain to place ${tapTool === 'crystal' ? 'Bio-Crystal' : 'Hazard'}`);
  }
});

btnExplore.addEventListener('click', () => {
  brain.boostExploration();
  showToast('Boosted exploration (ε = 45%)');
});

btnNewSeed.addEventListener('click', () => {
  const nextSeed = Math.floor(100 + Math.random() * 99000);
  world.regenerateEarth(nextSeed);
  prevRoverPos.set(world.agent.x, world.agent.y, world.agent.z);
  showToast(`New Earth terrain generated (#${nextSeed})`);
});

btnResetBrain.addEventListener('click', () => {
  brain.reset();
  world.episode = 1;
  world.bestEpisodeReward = -Infinity;
  world.totalCrystals = 0;
  world.rewardHistory = [];
  world.resetEpisode(true);
  showToast('Machine brain weights reset!');
});

btnSaveBrain.addEventListener('click', () => {
  try {
    const data = brain.serialize();
    localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
    showToast(`Saved brain (${brain.totalSteps} steps)`);
  } catch (err) {
    showToast('Could not save brain to storage', true);
  }
});

btnLoadBrain.addEventListener('click', () => {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      showToast('No saved brain found yet', true);
      return;
    }
    const parsed = JSON.parse(raw);
    if (brain.deserialize(parsed)) {
      algoSelect.value = brain.mode;
      showToast(`Loaded brain (${brain.totalSteps} steps)`);
    } else {
      showToast('Saved brain format incompatible', true);
    }
  } catch (err) {
    showToast('Failed to load saved brain', true);
  }
});

panelToggle.addEventListener('click', () => {
  hudPanel.classList.toggle('collapsed');
  panelToggle.textContent = hudPanel.classList.contains('collapsed') ? 'Show Brain HUD' : 'Hide HUD';
});

// Resize handler
window.addEventListener('resize', () => {
  const w = viewportEl.clientWidth;
  const h = Math.max(1, viewportEl.clientHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
});

function formatTimeOfDay(t) {
  const totalMins = Math.floor(t * 24 * 60);
  const hh = String(Math.floor(totalMins / 60) % 24).padStart(2, '0');
  const mm = String(totalMins % 60).padStart(2, '0');
  let phase = 'Night';
  if (t >= 0.21 && t < 0.32) phase = 'Dawn';
  else if (t >= 0.32 && t < 0.68) phase = 'Day';
  else if (t >= 0.68 && t < 0.79) phase = 'Dusk';
  return `${hh}:${mm} (${phase})`;
}

function updateStatsDOM() {
  statEpisode.textContent = world.episode;
  statSteps.textContent = brain.totalSteps.toLocaleString();
  statReward.textContent = world.episodeReward.toFixed(1);
  statBest.textContent = world.bestEpisodeReward === -Infinity ? '—' : world.bestEpisodeReward.toFixed(1);
  statCrystals.textContent = `${world.episodeCrystals} / ${world.totalCrystals}`;
  statEpsilon.textContent = brain.mode === 'dqn' ? `${Math.round(brain.epsilon * 100)}%` : 'Policy';
  statLoss.textContent = brain.lastLoss.toFixed(3);

  const ePct = Math.max(0, Math.min(100, Math.round(world.agent.energy)));
  energyFill.style.width = `${ePct}%`;
  energyFill.style.background =
    ePct > 55 ? 'linear-gradient(90deg, #10b981, #34d399)'
    : ePct > 25 ? 'linear-gradient(90deg, #f59e0b, #fbbf24)'
    : 'linear-gradient(90deg, #ef4444, #f87171)';
  energyText.textContent = `${ePct}%`;

  eventBanner.textContent = world.lastEventText;
  timeLabel.textContent = formatTimeOfDay(world.timeOfDay);
  if (world.dayCycleEnabled) {
    timeSlider.value = world.timeOfDay.toFixed(3);
  }
}

function animate(now) {
  requestAnimationFrame(animate);

  const realDt = Math.min(0.05, (now - lastFrameTime) / 1000);
  lastFrameTime = now;

  if (!paused) {
    accumulator += realDt * simSpeed;
    // Cap substeps per frame to prevent spiral of death on slow devices
    let substeps = 0;
    const maxSubsteps = Math.max(4, simSpeed * 3);
    while (accumulator >= SIM_DT && substeps < maxSubsteps) {
      world.stepRL(SIM_DT);
      accumulator -= SIM_DT;
      substeps++;
    }
    if (substeps >= maxSubsteps) {
      accumulator = 0;
    }
  }

  world.updateVisuals(realDt, simSpeed, paused);

  // Smooth Follow Camera
  const currPos = new THREE.Vector3(world.agent.x, Math.max(0, world.agent.y), world.agent.z);
  if (camMode === 'follow') {
    const delta = currPos.clone().sub(prevRoverPos);
    // Avoid huge camera snap on episode respawn
    if (delta.lengthSq() < 25) {
      camera.position.add(delta);
      controls.target.add(delta);
    } else {
      controls.target.lerp(currPos.clone().add(new THREE.Vector3(0, 0.8, 0)), 0.15);
    }
  }
  prevRoverPos.copy(currPos);

  controls.update();
  renderer.render(scene, camera);

  // Refresh Neural Net & Chart HUD at ~18 Hz to keep 3D viewport ultra smooth
  if (now - lastHudDraw > 55) {
    lastHudDraw = now;
    hud.drawNetwork(brain.getVisualSnapshot());
    hud.drawRewardChart(world.rewardHistory);
    updateStatsDOM();
  }
}

requestAnimationFrame(animate);
