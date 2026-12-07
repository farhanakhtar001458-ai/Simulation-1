import * as THREE from 'three';
import { EarthTerrain, PLAYABLE_LIMIT, SEA_LEVEL } from './terrain.js';

const RAY_ANGLES = [-0.87, -0.44, 0, 0.44, 0.87]; // -50°, -25°, 0°, +25°, +50°
const RAY_RANGE = 11.5;

function wrapAngle(a) {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

export class EarthWorld {
  constructor(scene, brain) {
    this.scene = scene;
    this.brain = brain;

    this.seed = 1337;
    this.terrain = new EarthTerrain(scene, this.seed);

    this.timeOfDay = 0.32; // 0..1 (0.25 dawn, 0.5 noon, 0.75 sunset, 0/1 midnight)
    this.dayCycleEnabled = true;
    this.daySpeed = 0.012; // full day every ~83s at 1x
    this.elapsedSim = 0;
    this.sunIntensity = 1.0;

    this.showRays = true;
    this.resources = [];
    this.hazards = [];
    this.particles = [];

    // Episode & Training Stats
    this.episode = 1;
    this.episodeStep = 0;
    this.episodeReward = 0;
    this.episodeCrystals = 0;
    this.totalCrystals = 0;
    this.bestEpisodeReward = -Infinity;
    this.rewardHistory = [];
    this.lastEventText = 'Exploring Earth terrain...';

    // Agent physics state
    this.agent = {
      x: 0,
      y: 0,
      z: 0,
      heading: 0,
      speed: 0,
      maxSpeed: 7.5,
      energy: 100,
      maxEnergy: 100,
      prevFoodDist: null,
      stuckCounter: 0,
    };

    this.currentState = new Float32Array(16);
    this.rayReadings = new Float32Array(5);

    this.buildLightingAndSky();
    this.buildAgentMesh();
    this.buildSensorRays();
    this.populateEntities();
    this.resetEpisode(true);
  }

  buildLightingAndSky() {
    this.hemiLight = new THREE.HemisphereLight(0x8fd4ff, 0x3b5c34, 0.75);
    this.scene.add(this.hemiLight);

    this.sunLight = new THREE.DirectionalLight(0xfff5db, 1.5);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.width = 1024;
    this.sunLight.shadow.mapSize.height = 1024;
    this.sunLight.shadow.camera.near = 5;
    this.sunLight.shadow.camera.far = 160;
    const d = 52;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.scene.add(this.sunLight);

    // Visible Sun & Moon orbs
    this.sunMesh = new THREE.Mesh(
      new THREE.SphereGeometry(2.6, 12, 12),
      new THREE.MeshBasicMaterial({ color: 0xffe885 })
    );
    this.scene.add(this.sunMesh);

    this.moonMesh = new THREE.Mesh(
      new THREE.SphereGeometry(1.7, 12, 12),
      new THREE.MeshBasicMaterial({ color: 0xdbeafe })
    );
    this.scene.add(this.moonMesh);

    // Starfield dome for night
    const starCount = 320;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(0.15 + Math.random() * 0.85);
      const r = 115;
      starPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      starPos[i * 3 + 1] = r * Math.cos(phi);
      starPos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    this.starMat = new THREE.PointsMaterial({
      color: 0xffffff,
      size: 0.75,
      transparent: true,
      opacity: 0,
    });
    this.stars = new THREE.Points(starGeo, this.starMat);
    this.scene.add(this.stars);

    this.skyColor = new THREE.Color(0x7bc8f6);
    this.scene.background = this.skyColor;
    this.scene.fog = new THREE.FogExp2(0x7bc8f6, 0.0065);
  }

  buildAgentMesh() {
    this.agentGroup = new THREE.Group();

    // Main Rover Body
    const chassis = new THREE.Mesh(
      new THREE.BoxGeometry(1.05, 0.45, 1.45),
      new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.35, metalness: 0.45 })
    );
    chassis.position.y = 0.42;
    chassis.castShadow = true;
    this.agentGroup.add(chassis);

    // Solar Panel Deck
    const solar = new THREE.Mesh(
      new THREE.BoxGeometry(0.86, 0.08, 0.9),
      new THREE.MeshStandardMaterial({ color: 0x1e3a8a, roughness: 0.2, metalness: 0.7 })
    );
    solar.position.set(0, 0.67, -0.15);
    this.agentGroup.add(solar);

    // Glowing AI Neural Brain Core
    this.brainCoreMat = new THREE.MeshStandardMaterial({
      color: 0x22d3ee,
      emissive: 0x06b6d4,
      emissiveIntensity: 1.4,
      roughness: 0.15,
    });
    this.brainCore = new THREE.Mesh(new THREE.OctahedronGeometry(0.28, 1), this.brainCoreMat);
    this.brainCore.position.set(0, 0.92, 0.1);
    this.agentGroup.add(this.brainCore);

    // Sensor Visor (front)
    const visor = new THREE.Mesh(
      new THREE.BoxGeometry(0.75, 0.16, 0.18),
      new THREE.MeshStandardMaterial({ color: 0x0f172a, emissive: 0x38bdf8, emissiveIntensity: 0.7 })
    );
    visor.position.set(0, 0.5, 0.72);
    this.agentGroup.add(visor);

    // 4 Articulated Wheels
    this.wheels = [];
    const wheelGeo = new THREE.CylinderGeometry(0.26, 0.26, 0.2, 12);
    wheelGeo.rotateZ(Math.PI / 2);
    const wheelMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.8 });

    const wheelOffsets = [
      [-0.6, 0.26, 0.48],
      [0.6, 0.26, 0.48],
      [-0.6, 0.26, -0.48],
      [0.6, 0.26, -0.48],
    ];
    for (const [wx, wy, wz] of wheelOffsets) {
      const w = new THREE.Mesh(wheelGeo, wheelMat);
      w.position.set(wx, wy, wz);
      w.castShadow = true;
      this.agentGroup.add(w);
      this.wheels.push(w);
    }

    // Night Headlight
    this.headlight = new THREE.SpotLight(0xe0f2fe, 0, 18, Math.PI / 4, 0.5, 1.2);
    this.headlight.position.set(0, 0.6, 0.75);
    this.headlightTarget = new THREE.Object3D();
    this.headlightTarget.position.set(0, 0.1, 7.0);
    this.agentGroup.add(this.headlight, this.headlightTarget);
    this.headlight.target = this.headlightTarget;

    this.scene.add(this.agentGroup);
  }

  buildSensorRays() {
    this.rayGroup = new THREE.Group();
    this.rayLines = [];
    for (let i = 0; i < RAY_ANGLES.length; i++) {
      const geo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0.55, 0),
        new THREE.Vector3(0, 0.55, RAY_RANGE),
      ]);
      const mat = new THREE.LineBasicMaterial({
        color: 0x34d399,
        transparent: true,
        opacity: 0.72,
      });
      const line = new THREE.Line(geo, mat);
      this.rayGroup.add(line);
      this.rayLines.push(line);
    }
    this.scene.add(this.rayGroup);
  }

  findValidLandSpot(minDistFromCenter = 5) {
    for (let attempt = 0; attempt < 250; attempt++) {
      const x = (Math.random() * 2 - 1) * (PLAYABLE_LIMIT - 4);
      const z = (Math.random() * 2 - 1) * (PLAYABLE_LIMIT - 4);
      if (x * x + z * z < minDistFromCenter * minDistFromCenter) continue;

      const y = this.terrain.getHeight(x, z);
      if (y < SEA_LEVEL + 0.5 || y > 7.8) continue;
      if (this.terrain.hasNearbyObstacle(x, z, 2.1)) continue;

      return { x, y, z };
    }
    // Safe fallback near origin
    const y = this.terrain.getHeight(4, 4);
    return { x: 4, y: Math.max(SEA_LEVEL + 1, y), z: 4 };
  }

  createResourceMesh(x, y, z) {
    const group = new THREE.Group();
    group.position.set(x, y + 0.9, z);

    const crystal = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.48, 0),
      new THREE.MeshStandardMaterial({
        color: 0x34d399,
        emissive: 0x10b981,
        emissiveIntensity: 0.95,
        roughness: 0.15,
        metalness: 0.2,
      })
    );
    crystal.scale.set(0.85, 1.35, 0.85);
    crystal.castShadow = true;
    group.add(crystal);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.55, 0.72, 18),
      new THREE.MeshBasicMaterial({
        color: 0x6ee7b7,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.55,
      })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = -0.65;
    group.add(ring);

    this.scene.add(group);
    return { x, y, z, baseY: y + 0.9, phase: Math.random() * Math.PI * 2, mesh: group };
  }

  createHazardMesh(x, y, z) {
    const group = new THREE.Group();
    group.position.set(x, y, z);

    const mound = new THREE.Mesh(
      new THREE.ConeGeometry(1.1, 0.65, 7),
      new THREE.MeshStandardMaterial({ color: 0x451a03, roughness: 0.95, flatShading: true })
    );
    mound.position.y = 0.25;
    group.add(mound);

    const core = new THREE.Mesh(
      new THREE.SphereGeometry(0.52, 10, 8),
      new THREE.MeshStandardMaterial({
        color: 0xf97316,
        emissive: 0xef4444,
        emissiveIntensity: 1.35,
        roughness: 0.3,
      })
    );
    core.position.y = 0.52;
    core.scale.set(1.1, 0.55, 1.1);
    group.add(core);

    this.scene.add(group);
    return { x, y, z, radius: 1.45, phase: Math.random() * Math.PI * 2, mesh: group, core };
  }

  populateEntities() {
    this.clearEntities();

    for (let i = 0; i < 15; i++) {
      const spot = this.findValidLandSpot(5);
      this.resources.push(this.createResourceMesh(spot.x, spot.y, spot.z));
    }

    for (let i = 0; i < 10; i++) {
      const spot = this.findValidLandSpot(9);
      this.hazards.push(this.createHazardMesh(spot.x, spot.y, spot.z));
    }
  }

  clearEntities() {
    for (const r of this.resources) {
      this.scene.remove(r.mesh);
    }
    for (const h of this.hazards) {
      this.scene.remove(h.mesh);
    }
    this.resources = [];
    this.hazards = [];
  }

  addUserCrystal(x, z) {
    const y = Math.max(SEA_LEVEL + 0.2, this.terrain.getHeight(x, z));
    if (this.resources.length > 26) {
      const old = this.resources.shift();
      this.scene.remove(old.mesh);
    }
    this.resources.push(this.createResourceMesh(x, y, z));
    this.lastEventText = 'Dropped Bio-Crystal on Earth!';
  }

  addUserHazard(x, z) {
    const y = this.terrain.getHeight(x, z);
    if (y < SEA_LEVEL) return;
    if (this.hazards.length > 18) {
      const old = this.hazards.shift();
      this.scene.remove(old.mesh);
    }
    this.hazards.push(this.createHazardMesh(x, y, z));
    this.lastEventText = 'Placed Geothermal Hazard!';
  }

  regenerateEarth(newSeed) {
    this.seed = newSeed;
    this.terrain.dispose();
    this.terrain = new EarthTerrain(this.scene, this.seed);
    this.populateEntities();
    this.resetEpisode(true);
    this.lastEventText = `Generated new Earth (Seed #${this.seed})`;
  }

  resetEpisode(isInitial = false) {
    if (!isInitial && this.episodeStep > 5) {
      this.rewardHistory.push(this.episodeReward);
      if (this.rewardHistory.length > 80) this.rewardHistory.shift();
      if (this.episodeReward > this.bestEpisodeReward) {
        this.bestEpisodeReward = this.episodeReward;
      }
      this.episode += 1;
    }

    // Spawn on safe central/random valid land
    let spawn = { x: 0, z: 0, y: this.terrain.getHeight(0, 0) };
    if (spawn.y < SEA_LEVEL + 0.5 || this.terrain.hasNearbyObstacle(0, 0, 1.8)) {
      spawn = this.findValidLandSpot(2);
    }

    this.agent.x = spawn.x;
    this.agent.z = spawn.z;
    this.agent.y = spawn.y;
    this.agent.heading = Math.random() * Math.PI * 2;
    this.agent.speed = 2.5;
    this.agent.energy = this.agent.maxEnergy;
    this.agent.stuckCounter = 0;

    this.episodeStep = 0;
    this.episodeReward = 0;
    this.episodeCrystals = 0;

    const nearestFood = this.findNearest(this.resources);
    this.agent.prevFoodDist = nearestFood ? nearestFood.dist : 20;

    this.computeSensors(this.currentState);
    this.syncAgentVisuals(0);
  }

  findNearest(list) {
    let best = null;
    let bestDistSq = Infinity;
    for (let i = 0; i < list.length; i++) {
      const item = list[i];
      const dx = item.x - this.agent.x;
      const dz = item.z - this.agent.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        best = { item, index: i, dist: Math.sqrt(dSq), dx, dz };
      }
    }
    return best;
  }

  castRay(angleOffset) {
    const dirAngle = this.agent.heading + angleOffset;
    const sinA = Math.sin(dirAngle);
    const cosA = Math.cos(dirAngle);
    const stepSize = 1.15;

    for (let d = stepSize; d <= RAY_RANGE; d += stepSize) {
      const rx = this.agent.x + sinA * d;
      const rz = this.agent.z + cosA * d;

      // World boundary check
      if (Math.abs(rx) > PLAYABLE_LIMIT || Math.abs(rz) > PLAYABLE_LIMIT) {
        return 1 - d / RAY_RANGE;
      }

      // Water check
      const h = this.terrain.getHeight(rx, rz);
      if (h < SEA_LEVEL - 0.1) {
        return 1 - d / RAY_RANGE;
      }

      // Obstacles (trees & rocks)
      for (let i = 0; i < this.terrain.obstacles.length; i++) {
        const o = this.terrain.obstacles[i];
        const dx = rx - o.x;
        const dz = rz - o.z;
        const hitR = o.radius + 0.65;
        if (dx * dx + dz * dz < hitR * hitR) {
          return 1 - d / RAY_RANGE;
        }
      }

      // Geothermal hazards
      for (let i = 0; i < this.hazards.length; i++) {
        const haz = this.hazards[i];
        const dx = rx - haz.x;
        const dz = rz - haz.z;
        if (dx * dx + dz * dz < (haz.radius + 0.5) * (haz.radius + 0.5)) {
          return 1 - d / RAY_RANGE;
        }
      }
    }
    return 0; // completely clear
  }

  computeSensors(outState) {
    const nearestFood = this.findNearest(this.resources);
    if (nearestFood) {
      const angleToFood = Math.atan2(nearestFood.dx, nearestFood.dz);
      const rel = wrapAngle(angleToFood - this.agent.heading);
      outState[0] = Math.sin(rel);
      outState[1] = Math.cos(rel);
      outState[2] = Math.max(0, 1 - nearestFood.dist / 45);
    } else {
      outState[0] = 0;
      outState[1] = 1;
      outState[2] = 0;
    }

    for (let i = 0; i < 5; i++) {
      const reading = this.castRay(RAY_ANGLES[i]);
      this.rayReadings[i] = reading;
      outState[3 + i] = reading;
    }

    // Forward slope
    const aheadX = this.agent.x + Math.sin(this.agent.heading) * 1.8;
    const aheadZ = this.agent.z + Math.cos(this.agent.heading) * 1.8;
    const hAhead = this.terrain.getHeight(aheadX, aheadZ);
    outState[8] = Math.max(-1, Math.min(1, (hAhead - this.agent.y) / 2.2));

    // Elevation, Energy, Speed, Sunlight
    outState[9] = Math.max(-1, Math.min(1, this.agent.y / 10));
    outState[10] = this.agent.energy / this.agent.maxEnergy;
    outState[11] = this.agent.speed / this.agent.maxSpeed;
    outState[12] = this.sunIntensity;

    // Nearest hazard
    const nearestHaz = this.findNearest(this.hazards);
    if (nearestHaz) {
      const angleToHaz = Math.atan2(nearestHaz.dx, nearestHaz.dz);
      const relH = wrapAngle(angleToHaz - this.agent.heading);
      outState[13] = Math.sin(relH);
      outState[14] = Math.cos(relH);
      outState[15] = Math.max(0, 1 - nearestHaz.dist / 18);
    } else {
      outState[13] = 0;
      outState[14] = -1;
      outState[15] = 0;
    }
  }

  stepRL(dt = 0.085) {
    this.elapsedSim += dt;
    this.episodeStep += 1;

    // 1. Brain picks action from currentState
    const action = this.brain.selectAction(this.currentState);

    // 2. Apply rover controls
    let turnRate = 0;
    let targetSpeed = this.agent.maxSpeed;
    switch (action) {
      case 0: // Cruise Forward
        turnRate = 0;
        targetSpeed = this.agent.maxSpeed;
        break;
      case 1: // Steer Left
        turnRate = 1.95;
        targetSpeed = this.agent.maxSpeed * 0.92;
        break;
      case 2: // Steer Right
        turnRate = -1.95;
        targetSpeed = this.agent.maxSpeed * 0.92;
        break;
      case 3: // Sharp Left
        turnRate = 3.8;
        targetSpeed = this.agent.maxSpeed * 0.65;
        break;
      case 4: // Sharp Right
        turnRate = -3.8;
        targetSpeed = this.agent.maxSpeed * 0.65;
        break;
    }

    this.agent.heading = wrapAngle(this.agent.heading + turnRate * dt);

    const prevH = this.agent.y;
    const nextX = this.agent.x + Math.sin(this.agent.heading) * targetSpeed * dt;
    const nextZ = this.agent.z + Math.cos(this.agent.heading) * targetSpeed * dt;
    const nextH = this.terrain.getHeight(nextX, nextZ);

    // Uphill speed penalty
    const slope = Math.max(0, (nextH - prevH) / Math.max(0.05, targetSpeed * dt));
    const effectiveFactor = Math.max(0.4, 1 - slope * 0.35);
    this.agent.speed = targetSpeed * effectiveFactor;

    let candX = this.agent.x + Math.sin(this.agent.heading) * this.agent.speed * dt;
    let candZ = this.agent.z + Math.cos(this.agent.heading) * this.agent.speed * dt;

    let reward = -0.025; // small baseline step cost
    let done = false;

    // World boundary collision
    if (Math.abs(candX) > PLAYABLE_LIMIT || Math.abs(candZ) > PLAYABLE_LIMIT) {
      candX = Math.max(-PLAYABLE_LIMIT, Math.min(PLAYABLE_LIMIT, candX));
      candZ = Math.max(-PLAYABLE_LIMIT, Math.min(PLAYABLE_LIMIT, candZ));
      this.agent.heading = wrapAngle(this.agent.heading + Math.PI * 0.75);
      reward -= 1.4;
      this.lastEventText = 'Hit world boundary (-1.4)';
    }

    // Obstacle collision (trees & rocks)
    for (let i = 0; i < this.terrain.obstacles.length; i++) {
      const o = this.terrain.obstacles[i];
      const dx = candX - o.x;
      const dz = candZ - o.z;
      const minD = o.radius + 0.65;
      const dSq = dx * dx + dz * dz;
      if (dSq < minD * minD) {
        const d = Math.sqrt(dSq) || 0.01;
        candX = o.x + (dx / d) * minD;
        candZ = o.z + (dz / d) * minD;
        reward -= 1.25;
        this.agent.energy -= 2.2;
        this.lastEventText = `Bumped ${o.type} (-1.25)`;
        break;
      }
    }

    this.agent.x = candX;
    this.agent.z = candZ;
    this.agent.y = this.terrain.getHeight(candX, candZ);

    // Water check
    if (this.agent.y < SEA_LEVEL - 0.15) {
      reward -= 1.6;
      this.agent.energy -= 7.5 * dt;
      if (this.agent.y < SEA_LEVEL - 0.7) {
        reward -= 10.0;
        done = true;
        this.lastEventText = 'Submerged in deep ocean! (-10.0)';
      } else {
        this.lastEventText = 'Wading in water (-1.6)';
      }
    }

    // Geothermal hazard check
    for (let i = 0; i < this.hazards.length; i++) {
      const haz = this.hazards[i];
      const dx = this.agent.x - haz.x;
      const dz = this.agent.z - haz.z;
      if (dx * dx + dz * dz < haz.radius * haz.radius) {
        reward -= 12.0;
        done = true;
        this.lastEventText = 'Hit Geothermal Hazard! (-12.0)';
        break;
      }
    }

    // Crystal collection
    for (let i = this.resources.length - 1; i >= 0; i--) {
      const res = this.resources[i];
      const dx = this.agent.x - res.x;
      const dz = this.agent.z - res.z;
      if (dx * dx + dz * dz < 1.55 * 1.55) {
        reward += 15.0;
        this.agent.energy = Math.min(this.agent.maxEnergy, this.agent.energy + 42);
        this.episodeCrystals += 1;
        this.totalCrystals += 1;
        this.lastEventText = 'Collected Bio-Crystal! (+15.0)';

        // Respawn crystal at new location
        this.scene.remove(res.mesh);
        this.resources.splice(i, 1);
        const spot = this.findValidLandSpot(5);
        this.resources.push(this.createResourceMesh(spot.x, spot.y, spot.z));
      }
    }

    // Potential-based shaping toward nearest crystal (prevents spinning in place)
    const nearestFood = this.findNearest(this.resources);
    if (nearestFood) {
      if (this.agent.prevFoodDist !== null) {
        const deltaDist = this.agent.prevFoodDist - nearestFood.dist;
        // Clamp delta so crystal respawn jumps don't distort reward
        if (Math.abs(deltaDist) < 4.0) {
          reward += deltaDist * 0.45;
        }
      }
      this.agent.prevFoodDist = nearestFood.dist;
    }

    // Solar metabolism: sunny day recharges slightly, cold night drains faster
    const solarRecharge = this.sunIntensity > 0.35 ? 1.15 * this.sunIntensity * dt : 0;
    const basalDrain = (2.6 + (1 - this.sunIntensity) * 1.1) * dt;
    this.agent.energy = Math.min(this.agent.maxEnergy, this.agent.energy + solarRecharge - basalDrain);

    if (this.agent.energy <= 0) {
      this.agent.energy = 0;
      reward -= 8.0;
      done = true;
      this.lastEventText = 'Energy depleted (-8.0)';
    }

    if (this.episodeStep >= 900) {
      done = true;
      reward += 4.0;
      this.lastEventText = 'Survived full episode! (+4.0)';
    }

    // 3. Observe next state & train brain!
    const nextState = new Float32Array(16);
    this.computeSensors(nextState);
    this.brain.observe(this.currentState, action, reward, nextState, done);
    this.currentState.set(nextState);
    this.episodeReward += reward;

    if (done) {
      this.resetEpisode(false);
    }
  }

  updateVisuals(realDt, simSpeedMultiplier, paused) {
    // Update day/night cycle
    if (!paused && this.dayCycleEnabled) {
      this.timeOfDay = (this.timeOfDay + this.daySpeed * realDt * Math.min(simSpeedMultiplier, 4)) % 1;
    }

    this.updateSkyAndSun();
    this.terrain.updateEnvironment(performance.now() * 0.001, paused ? 0 : realDt, this.sunIntensity);

    // Animate Bio-Crystals & Hazards
    const t = performance.now() * 0.001;
    for (let i = 0; i < this.resources.length; i++) {
      const r = this.resources[i];
      r.mesh.position.y = r.baseY + Math.sin(t * 2.6 + r.phase) * 0.22;
      r.mesh.rotation.y = t * 1.4 + r.phase;
    }
    for (let i = 0; i < this.hazards.length; i++) {
      const h = this.hazards[i];
      h.core.material.emissiveIntensity = 1.0 + Math.sin(t * 4.5 + h.phase) * 0.45;
    }

    this.syncAgentVisuals(paused ? 0 : realDt);
  }

  updateSkyAndSun() {
    // 0.25 = sunrise, 0.5 = noon, 0.75 = sunset, 0/1 = midnight
    const sunAngle = (this.timeOfDay - 0.25) * Math.PI * 2;
    const sunY = Math.sin(sunAngle) * 75;
    const sunX = Math.cos(sunAngle) * 75;
    const sunZ = 28;

    this.sunLight.position.set(sunX, sunY, sunZ);
    this.sunMesh.position.set(sunX * 1.15, sunY * 1.15, sunZ * 1.15);
    this.moonMesh.position.set(-sunX * 1.15, -sunY * 1.15, -sunZ * 1.15);

    this.sunIntensity = Math.max(0, Math.sin(sunAngle));
    const twilight = Math.max(0, 1 - Math.abs(Math.sin(sunAngle)) * 3.5);

    this.sunLight.intensity = 0.12 + this.sunIntensity * 1.55;
    this.hemiLight.intensity = 0.22 + this.sunIntensity * 0.62;

    // Sky color interpolation: Night -> Dawn/Dusk -> Day
    const nightCol = new THREE.Color(0x070d1f);
    const duskCol = new THREE.Color(0xe07a5f);
    const dayCol = new THREE.Color(0x7cc8f8);

    this.skyColor.copy(nightCol).lerp(dayCol, Math.pow(this.sunIntensity, 0.65));
    if (twilight > 0.05) {
      this.skyColor.lerp(duskCol, twilight * 0.55);
    }

    this.scene.background.copy(this.skyColor);
    this.scene.fog.color.copy(this.skyColor);

    this.sunMesh.visible = sunY > -6;
    this.moonMesh.visible = sunY < 10;
    this.starMat.opacity = Math.max(0, (0.28 - this.sunIntensity) * 3.2);

    // Auto headlights at dusk/night
    this.headlight.intensity = this.sunIntensity < 0.35 ? (0.35 - this.sunIntensity) * 14 : 0;
  }

  syncAgentVisuals(dt) {
    const surfaceY = Math.max(SEA_LEVEL - 0.25, this.agent.y);
    this.agentGroup.position.set(this.agent.x, surfaceY, this.agent.z);

    // Align rover tilt smoothly to Earth terrain normal
    const normal = this.terrain.getNormal(this.agent.x, this.agent.z);
    const forward = new THREE.Vector3(Math.sin(this.agent.heading), 0, Math.cos(this.agent.heading));
    const right = new THREE.Vector3().crossVectors(normal, forward).normalize();
    const tiltedForward = new THREE.Vector3().crossVectors(right, normal).normalize();
    const rotMat = new THREE.Matrix4().makeBasis(right, normal, tiltedForward);
    this.agentGroup.quaternion.setFromRotationMatrix(rotMat);

    // Spin wheels & pulse brain core
    for (let i = 0; i < this.wheels.length; i++) {
      this.wheels[i].rotation.x += this.agent.speed * dt * 1.8;
    }

    const pulse = 0.8 + Math.sin(performance.now() * 0.008) * 0.35;
    this.brainCore.rotation.y += dt * 2.2;
    this.brainCoreMat.color.setHex(this.brain.isExploring ? 0xfbbf24 : 0x22d3ee);
    this.brainCoreMat.emissive.setHex(this.brain.isExploring ? 0xd97706 : 0x06b6d4);
    this.brainCoreMat.emissiveIntensity = pulse;

    // Update 3D sensor ray lines
    this.rayGroup.visible = this.showRays;
    if (this.showRays) {
      this.rayGroup.position.set(this.agent.x, surfaceY + 0.55, this.agent.z);
      this.rayGroup.rotation.y = this.agent.heading;
      for (let i = 0; i < RAY_ANGLES.length; i++) {
        const line = this.rayLines[i];
        const danger = this.rayReadings[i]; // 0 = clear, 1 = close
        const len = danger > 0 ? RAY_RANGE * (1 - danger) : RAY_RANGE;
        const angle = RAY_ANGLES[i];

        const pos = line.geometry.attributes.position;
        pos.setXYZ(1, Math.sin(angle) * len, 0, Math.cos(angle) * len);
        pos.needsUpdate = true;

        if (danger > 0.55) {
          line.material.color.setHex(0xf43f5e); // red imminent
        } else if (danger > 0.1) {
          line.material.color.setHex(0xfbbf24); // amber detected
        } else {
          line.material.color.setHex(0x34d399); // green clear
        }
      }
    }
  }
}
