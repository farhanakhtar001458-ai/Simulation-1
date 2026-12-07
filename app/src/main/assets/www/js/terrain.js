import * as THREE from 'three';
import { SeededNoise } from './noise.js';

export const WORLD_SIZE = 100;
export const HALF_WORLD = WORLD_SIZE / 2;
export const PLAYABLE_LIMIT = 46.5;
export const SEA_LEVEL = -1.15;

export class EarthTerrain {
  constructor(scene, seed = 1337) {
    this.scene = scene;
    this.seed = seed;
    this.noise = new SeededNoise(seed);

    this.group = new THREE.Group();
    this.scene.add(this.group);

    this.obstacles = []; // { x, z, radius, type }
    this.clouds = [];
    this.waterGeo = null;
    this.waterBaseY = null;

    this.buildTerrain();
    this.buildWater();
    this.buildTreesAndRocks();
    this.buildClouds();
  }

  getHeight(x, z) {
    const scale = 0.032;
    const base = this.noise.fbm(x * scale, z * scale, 5, 2.05, 0.5);
    const detail = this.noise.fbm(x * 0.09 + 31.7, z * 0.09 - 18.2, 3, 2.1, 0.45);

    // Ridge noise for dramatic Earth mountain ranges
    const ridgeRaw = 1 - Math.abs(this.noise.noise2D(x * 0.025 - 12.4, z * 0.025 + 7.1));
    const ridge = ridgeRaw * ridgeRaw;

    // Gentle bowl/island falloff near edges so borders feel like coastal ocean
    const distNorm = Math.sqrt(x * x + z * z) / (HALF_WORLD * 1.05);
    const edgeDrop = Math.max(0, distNorm - 0.72) * 14.0;

    // Keep spawn basin around (0, 0) relatively gentle & above sea level
    const centerDist = Math.sqrt(x * x + z * z);
    const centerLift = Math.exp(-(centerDist * centerDist) / 220) * 2.1;

    return base * 10.5 + detail * 2.2 + ridge * 5.2 + centerLift - edgeDrop - 0.8;
  }

  getNormal(x, z) {
    const eps = 0.4;
    const hL = this.getHeight(x - eps, z);
    const hR = this.getHeight(x + eps, z);
    const hD = this.getHeight(x, z - eps);
    const hU = this.getHeight(x, z + eps);
    return new THREE.Vector3(hL - hR, 2 * eps, hD - hU).normalize();
  }

  getBiomeColor(h, slope) {
    const c = new THREE.Color();
    if (h < SEA_LEVEL - 0.6) {
      c.set('#144a73'); // Deep ocean/lakebed
    } else if (h < SEA_LEVEL + 0.15) {
      c.set('#287294'); // Shallow turquoise waterbed
    } else if (h < SEA_LEVEL + 0.95) {
      c.set('#d8c488'); // Sandy shoreline
    } else if (slope > 0.48 && h > 2.2) {
      c.set('#6e6862'); // Steep rocky cliff
    } else if (h < 2.8) {
      c.set('#4c9442'); // Lush valley meadow
    } else if (h < 5.6) {
      c.set('#397536'); // Highland forest green
    } else if (h < 8.4) {
      c.set('#6d6963'); // Alpine rock
    } else {
      c.set('#eef4fa'); // Mountain snow cap
    }
    return c;
  }

  buildTerrain() {
    const segments = 96;
    const geo = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE, segments, segments);
    geo.rotateX(-Math.PI / 2);

    const pos = geo.attributes.position;
    const colors = new Float32Array(pos.count * 3);

    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      const y = this.getHeight(x, z);
      pos.setY(i, y);
    }

    geo.computeVertexNormals();
    const norm = geo.attributes.normal;

    for (let i = 0; i < pos.count; i++) {
      const y = pos.getY(i);
      const ny = norm.getY(i);
      const slope = 1 - Math.max(0, ny);
      const col = this.getBiomeColor(y, slope);

      // Subtle micro-variation so low-poly terrain looks organic
      const jitter = (this.noise.noise2D(pos.getX(i) * 0.4, pos.getZ(i) * 0.4)) * 0.04;
      colors[i * 3] = Math.min(1, Math.max(0, col.r + jitter));
      colors[i * 3 + 1] = Math.min(1, Math.max(0, col.g + jitter));
      colors[i * 3 + 2] = Math.min(1, Math.max(0, col.b + jitter));
    }

    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.88,
      metalness: 0.04,
      flatShading: true,
    });

    this.terrainMesh = new THREE.Mesh(geo, mat);
    this.terrainMesh.receiveShadow = true;
    this.terrainMesh.castShadow = false;
    this.group.add(this.terrainMesh);
  }

  buildWater() {
    const waterSegs = 44;
    const geo = new THREE.PlaneGeometry(WORLD_SIZE * 1.15, WORLD_SIZE * 1.15, waterSegs, waterSegs);
    geo.rotateX(-Math.PI / 2);
    this.waterGeo = geo;

    const mat = new THREE.MeshStandardMaterial({
      color: 0x1e88b8,
      transparent: true,
      opacity: 0.76,
      roughness: 0.16,
      metalness: 0.35,
      flatShading: true,
    });

    this.waterMesh = new THREE.Mesh(geo, mat);
    this.waterMesh.position.y = SEA_LEVEL;
    this.waterMesh.receiveShadow = true;
    this.group.add(this.waterMesh);
  }

  buildTreesAndRocks() {
    // Deterministic placement using seeded PRNG
    const rand = this.noise.rand;

    const trunkGeo = new THREE.CylinderGeometry(0.16, 0.24, 1.0, 6);
    const trunkMat = new THREE.MeshStandardMaterial({ color: 0x6b482f, roughness: 0.9, flatShading: true });

    const pineGeo1 = new THREE.ConeGeometry(0.95, 1.8, 6);
    const pineGeo2 = new THREE.ConeGeometry(0.72, 1.4, 6);
    const pineMat = new THREE.MeshStandardMaterial({ color: 0x2c6e37, roughness: 0.8, flatShading: true });

    const broadleafGeo = new THREE.DodecahedronGeometry(0.92, 0);
    const broadleafMat = new THREE.MeshStandardMaterial({ color: 0x458e3c, roughness: 0.8, flatShading: true });

    const rockGeo = new THREE.DodecahedronGeometry(1.0, 0);
    const rockMat = new THREE.MeshStandardMaterial({ color: 0x767471, roughness: 0.92, flatShading: true });

    // Place ~65 trees on lush grass / forest elevations away from origin spawn
    let treesPlaced = 0;
    let attempts = 0;
    while (treesPlaced < 65 && attempts < 600) {
      attempts++;
      const x = (rand() * 2 - 1) * (PLAYABLE_LIMIT - 3);
      const z = (rand() * 2 - 1) * (PLAYABLE_LIMIT - 3);
      if (x * x + z * z < 36) continue; // Keep central spawn clear

      const y = this.getHeight(x, z);
      const n = this.getNormal(x, z);
      const slope = 1 - n.y;

      if (y > SEA_LEVEL + 1.2 && y < 6.2 && slope < 0.32) {
        if (this.hasNearbyObstacle(x, z, 2.8)) continue;

        const tree = new THREE.Group();
        const scale = 0.85 + rand() * 0.65;
        tree.position.set(x, y - 0.1, z);
        tree.scale.setScalar(scale);

        const trunk = new THREE.Mesh(trunkGeo, trunkMat);
        trunk.position.y = 0.5;
        trunk.castShadow = true;
        tree.add(trunk);

        if (y > 3.2 || rand() > 0.45) {
          // Pine tree
          const c1 = new THREE.Mesh(pineGeo1, pineMat);
          c1.position.y = 1.65;
          c1.castShadow = true;
          const c2 = new THREE.Mesh(pineGeo2, pineMat);
          c2.position.y = 2.45;
          c2.castShadow = true;
          tree.add(c1, c2);
        } else {
          // Broadleaf tree
          const crown = new THREE.Mesh(broadleafGeo, broadleafMat);
          crown.position.y = 1.55;
          crown.scale.set(1.05, 0.9, 1.05);
          crown.castShadow = true;
          tree.add(crown);
        }

        this.group.add(tree);
        this.obstacles.push({ x, z, radius: 0.72 * scale, type: 'tree' });
        treesPlaced++;
      }
    }

    // Place ~32 boulders
    let rocksPlaced = 0;
    attempts = 0;
    while (rocksPlaced < 32 && attempts < 450) {
      attempts++;
      const x = (rand() * 2 - 1) * (PLAYABLE_LIMIT - 3);
      const z = (rand() * 2 - 1) * (PLAYABLE_LIMIT - 3);
      if (x * x + z * z < 42) continue;

      const y = this.getHeight(x, z);
      if (y > SEA_LEVEL + 0.3 && y < 9.5) {
        if (this.hasNearbyObstacle(x, z, 3.0)) continue;

        const rScale = 0.65 + rand() * 0.95;
        const rock = new THREE.Mesh(rockGeo, rockMat);
        rock.position.set(x, y + rScale * 0.25, z);
        rock.scale.set(rScale * 1.15, rScale * 0.78, rScale * 0.95);
        rock.rotation.set(rand() * 2, rand() * Math.PI, rand() * 2);
        rock.castShadow = true;
        rock.receiveShadow = true;

        this.group.add(rock);
        this.obstacles.push({ x, z, radius: rScale * 0.95, type: 'rock' });
        rocksPlaced++;
      }
    }
  }

  hasNearbyObstacle(x, z, minDist) {
    for (let i = 0; i < this.obstacles.length; i++) {
      const o = this.obstacles[i];
      const dx = o.x - x;
      const dz = o.z - z;
      if (dx * dx + dz * dz < minDist * minDist) return true;
    }
    return false;
  }

  buildClouds() {
    const cloudGeo = new THREE.DodecahedronGeometry(1, 0);
    const cloudMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.95,
      transparent: true,
      opacity: 0.84,
      flatShading: true,
    });
    this.cloudMat = cloudMat;

    const rand = this.noise.rand;
    for (let i = 0; i < 14; i++) {
      const cloud = new THREE.Group();
      const puffs = 3 + Math.floor(rand() * 3);
      for (let p = 0; p < puffs; p++) {
        const puff = new THREE.Mesh(cloudGeo, cloudMat);
        puff.position.set((p - puffs / 2) * 1.7 + rand() * 0.5, rand() * 0.6, (rand() - 0.5) * 1.4);
        const s = 1.4 + rand() * 1.2;
        puff.scale.set(s * 1.3, s * 0.75, s);
        cloud.add(puff);
      }
      cloud.position.set(
        (rand() * 2 - 1) * HALF_WORLD,
        18 + rand() * 7,
        (rand() * 2 - 1) * HALF_WORLD
      );
      cloud.userData.speed = 0.6 + rand() * 0.8;
      this.group.add(cloud);
      this.clouds.push(cloud);
    }
  }

  updateEnvironment(timeSec, dt, sunIntensity) {
    // Animate gentle ocean/lake waves
    if (this.waterGeo) {
      const pos = this.waterGeo.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const z = pos.getZ(i);
        const wave = Math.sin(x * 0.22 + timeSec * 1.6) * 0.08 + Math.cos(z * 0.26 + timeSec * 1.25) * 0.07;
        pos.setY(i, wave);
      }
      pos.needsUpdate = true;
    }

    // Drift clouds gently across Earth sky
    for (let i = 0; i < this.clouds.length; i++) {
      const c = this.clouds[i];
      c.position.x += c.userData.speed * dt;
      if (c.position.x > HALF_WORLD + 12) {
        c.position.x = -HALF_WORLD - 12;
      }
    }

    if (this.cloudMat) {
      const shade = 0.35 + sunIntensity * 0.65;
      this.cloudMat.color.setRGB(shade, shade, Math.min(1, shade + 0.05));
    }
  }

  dispose() {
    this.scene.remove(this.group);
    this.group.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) obj.material.dispose();
    });
  }
}
