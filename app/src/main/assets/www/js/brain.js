/**
 * Real-Time Reinforcement Learning Machine Brain
 * Supports:
 *  - Double DQN with Experience Replay, Soft Target Network & Adam Optimizer
 *  - Online Advantage Actor-Critic (A2C TD-0) with Entropy Regularization
 */

class DenseNet {
  constructor(layerSizes, activations, lr = 0.002) {
    this.sizes = layerSizes;
    this.activations = activations; // e.g. ['leaky_relu', 'leaky_relu', 'linear']
    this.lr = lr;
    this.t = 0;

    this.weights = [];
    this.biases = [];
    this.mW = [];
    this.vW = [];
    this.mB = [];
    this.vB = [];

    // Cached activations & pre-activations for backprop & HUD visualization
    this.lastInputs = new Float32Array(layerSizes[0]);
    this.layerZ = [];
    this.layerA = [];

    for (let l = 0; l < layerSizes.length - 1; l++) {
      const inDim = layerSizes[l];
      const outDim = layerSizes[l + 1];
      const scale = Math.sqrt(2 / (inDim + outDim));

      const w = new Float32Array(inDim * outDim);
      for (let i = 0; i < w.length; i++) {
        // Box-Muller / uniform Xavier-He hybrid
        w[i] = (Math.random() * 2 - 1) * scale * 1.25;
      }

      this.weights.push(w);
      this.biases.push(new Float32Array(outDim));
      this.mW.push(new Float32Array(w.length));
      this.vW.push(new Float32Array(w.length));
      this.mB.push(new Float32Array(outDim));
      this.vB.push(new Float32Array(outDim));

      this.layerZ.push(new Float32Array(outDim));
      this.layerA.push(new Float32Array(outDim));
    }
  }

  activate(x, type) {
    if (type === 'leaky_relu') return x > 0 ? x : 0.05 * x;
    if (type === 'tanh') return Math.tanh(x);
    return x; // linear
  }

  activateDeriv(z, a, type) {
    if (type === 'leaky_relu') return z > 0 ? 1 : 0.05;
    if (type === 'tanh') return 1 - a * a;
    return 1;
  }

  forward(input) {
    this.lastInputs.set(input);
    let curr = input;

    for (let l = 0; l < this.weights.length; l++) {
      const inDim = this.sizes[l];
      const outDim = this.sizes[l + 1];
      const W = this.weights[l];
      const b = this.biases[l];
      const Z = this.layerZ[l];
      const A = this.layerA[l];
      const act = this.activations[l];

      for (let j = 0; j < outDim; j++) {
        let sum = b[j];
        const offset = j * inDim;
        for (let i = 0; i < inDim; i++) {
          sum += W[offset + i] * curr[i];
        }
        Z[j] = sum;
        A[j] = this.activate(sum, act);
      }
      curr = A;
    }

    return curr;
  }

  /**
   * Accumulate gradients given output layer error dL/dA (length = outDim)
   */
  accumulateGrads(dOut, gradW, gradB) {
    let delta = dOut;

    for (let l = this.weights.length - 1; l >= 0; l--) {
      const inDim = this.sizes[l];
      const outDim = this.sizes[l + 1];
      const W = this.weights[l];
      const Z = this.layerZ[l];
      const A = this.layerA[l];
      const prevA = l === 0 ? this.lastInputs : this.layerA[l - 1];
      const act = this.activations[l];

      const dZ = new Float32Array(outDim);
      for (let j = 0; j < outDim; j++) {
        dZ[j] = delta[j] * this.activateDeriv(Z[j], A[j], act);
        gradB[l][j] += dZ[j];
        const offset = j * inDim;
        for (let i = 0; i < inDim; i++) {
          gradW[l][offset + i] += dZ[j] * prevA[i];
        }
      }

      if (l > 0) {
        const nextDelta = new Float32Array(inDim);
        for (let j = 0; j < outDim; j++) {
          const offset = j * inDim;
          const dj = dZ[j];
          for (let i = 0; i < inDim; i++) {
            nextDelta[i] += W[offset + i] * dj;
          }
        }
        delta = nextDelta;
      }
    }
  }

  createZeroGrads() {
    return {
      gW: this.weights.map((w) => new Float32Array(w.length)),
      gB: this.biases.map((b) => new Float32Array(b.length)),
    };
  }

  applyAdam(gW, gB, batchScale = 1, clipNorm = 2.0) {
    this.t += 1;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const b1Corr = 1 - Math.pow(beta1, this.t);
    const b2Corr = 1 - Math.pow(beta2, this.t);

    // Global gradient norm clipping
    let sqSum = 0;
    for (let l = 0; l < this.weights.length; l++) {
      const gw = gW[l];
      const gb = gB[l];
      for (let i = 0; i < gw.length; i++) {
        const g = gw[i] * batchScale;
        sqSum += g * g;
      }
      for (let i = 0; i < gb.length; i++) {
        const g = gb[i] * batchScale;
        sqSum += g * g;
      }
    }
    const norm = Math.sqrt(sqSum);
    const clip = norm > clipNorm ? clipNorm / norm : 1.0;

    for (let l = 0; l < this.weights.length; l++) {
      const W = this.weights[l];
      const B = this.biases[l];
      const gw = gW[l];
      const gb = gB[l];
      const mW = this.mW[l];
      const vW = this.vW[l];
      const mB = this.mB[l];
      const vB = this.vB[l];

      for (let i = 0; i < W.length; i++) {
        const g = gw[i] * batchScale * clip;
        mW[i] = beta1 * mW[i] + (1 - beta1) * g;
        vW[i] = beta2 * vW[i] + (1 - beta2) * g * g;
        const mHat = mW[i] / b1Corr;
        const vHat = vW[i] / b2Corr;
        W[i] -= (this.lr * mHat) / (Math.sqrt(vHat) + eps);
      }

      for (let i = 0; i < B.length; i++) {
        const g = gb[i] * batchScale * clip;
        mB[i] = beta1 * mB[i] + (1 - beta1) * g;
        vB[i] = beta2 * vB[i] + (1 - beta2) * g * g;
        const mHat = mB[i] / b1Corr;
        const vHat = vB[i] / b2Corr;
        B[i] -= (this.lr * mHat) / (Math.sqrt(vHat) + eps);
      }
    }
  }

  copyFrom(other, tau = 1.0) {
    for (let l = 0; l < this.weights.length; l++) {
      const dstW = this.weights[l];
      const srcW = other.weights[l];
      for (let i = 0; i < dstW.length; i++) {
        dstW[i] = dstW[i] * (1 - tau) + srcW[i] * tau;
      }
      const dstB = this.biases[l];
      const srcB = other.biases[l];
      for (let i = 0; i < dstB.length; i++) {
        dstB[i] = dstB[i] * (1 - tau) + srcB[i] * tau;
      }
    }
  }

  serialize() {
    return {
      sizes: this.sizes,
      activations: this.activations,
      weights: this.weights.map((w) => Array.from(w)),
      biases: this.biases.map((b) => Array.from(b)),
    };
  }

  deserialize(data) {
    if (!data || !data.weights || data.weights.length !== this.weights.length) return false;
    for (let l = 0; l < this.weights.length; l++) {
      if (data.weights[l].length !== this.weights[l].length) return false;
      this.weights[l].set(data.weights[l]);
      this.biases[l].set(data.biases[l]);
      this.mW[l].fill(0);
      this.vW[l].fill(0);
      this.mB[l].fill(0);
      this.vB[l].fill(0);
    }
    this.t = 0;
    return true;
  }
}

export const INPUT_LABELS = [
  'Food sin θ',
  'Food cos θ',
  'Food Near',
  'Ray -50°',
  'Ray -25°',
  'Ray 0°',
  'Ray +25°',
  'Ray +50°',
  'Slope',
  'Elevation',
  'Energy',
  'Speed',
  'Sunlight',
  'Haz sin θ',
  'Haz cos θ',
  'Haz Near',
];

export const ACTION_LABELS = ['Forward', 'Steer L', 'Steer R', 'Sharp L', 'Sharp R'];

export class MachineBrain {
  constructor(mode = 'dqn') {
    this.inputSize = 16;
    this.actionSize = 5;
    this.mode = mode; // 'dqn' | 'a2c'

    // DQN Networks
    this.onlineNet = new DenseNet([16, 32, 24, 5], ['leaky_relu', 'leaky_relu', 'linear'], 0.0022);
    this.targetNet = new DenseNet([16, 32, 24, 5], ['leaky_relu', 'leaky_relu', 'linear'], 0.0022);
    this.targetNet.copyFrom(this.onlineNet, 1.0);

    // Actor-Critic Networks
    this.actorNet = new DenseNet([16, 32, 24, 5], ['tanh', 'tanh', 'linear'], 0.0018);
    this.criticNet = new DenseNet([16, 32, 24, 1], ['tanh', 'tanh', 'linear'], 0.0028);

    // Hyperparameters
    this.gamma = 0.96;
    this.epsilon = 0.95;
    this.epsilonMin = 0.06;
    this.epsilonDecay = 0.99935;
    this.tau = 0.015;
    this.batchSize = 32;
    this.replayCapacity = 8000;
    this.replayBuffer = [];
    this.replayIdx = 0;

    // Live Telemetry
    this.totalSteps = 0;
    this.lastLoss = 0;
    this.lastOutputs = new Float32Array(this.actionSize);
    this.lastProbs = new Float32Array(this.actionSize);
    this.lastAction = 0;
    this.lastValue = 0;
    this.isExploring = false;
  }

  setMode(mode) {
    this.mode = mode;
  }

  softmax(logits) {
    let maxL = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxL) maxL = logits[i];
    }
    const probs = new Float32Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(Math.max(-20, Math.min(20, logits[i] - maxL)));
      probs[i] = e;
      sum += e;
    }
    for (let i = 0; i < logits.length; i++) {
      probs[i] /= sum || 1;
    }
    return probs;
  }

  selectAction(state) {
    if (this.mode === 'dqn') {
      const qValues = this.onlineNet.forward(state);
      this.lastOutputs.set(qValues);
      this.lastProbs.set(this.softmax(qValues));

      let bestA = 0;
      let bestQ = qValues[0];
      for (let i = 1; i < qValues.length; i++) {
        if (qValues[i] > bestQ) {
          bestQ = qValues[i];
          bestA = i;
        }
      }
      this.lastValue = bestQ;

      if (Math.random() < this.epsilon) {
        this.isExploring = true;
        this.lastAction = Math.floor(Math.random() * this.actionSize);
      } else {
        this.isExploring = false;
        this.lastAction = bestA;
      }
      return this.lastAction;
    } else {
      // Actor-Critic
      const logits = this.actorNet.forward(state);
      const probs = this.softmax(logits);
      this.lastOutputs.set(logits);
      this.lastProbs.set(probs);

      const v = this.criticNet.forward(state)[0];
      this.lastValue = v;
      this.isExploring = false;

      const r = Math.random();
      let acc = 0;
      let chosen = this.actionSize - 1;
      for (let i = 0; i < probs.length; i++) {
        acc += probs[i];
        if (r <= acc) {
          chosen = i;
          break;
        }
      }
      this.lastAction = chosen;
      return chosen;
    }
  }

  observe(state, action, reward, nextState, done) {
    this.totalSteps += 1;

    if (this.mode === 'dqn') {
      // Store transition in circular replay buffer
      const entry = {
        s: new Float32Array(state),
        a: action,
        r: reward,
        ns: new Float32Array(nextState),
        d: done ? 1 : 0,
      };
      if (this.replayBuffer.length < this.replayCapacity) {
        this.replayBuffer.push(entry);
      } else {
        this.replayBuffer[this.replayIdx] = entry;
        this.replayIdx = (this.replayIdx + 1) % this.replayCapacity;
      }

      if (this.epsilon > this.epsilonMin) {
        this.epsilon = Math.max(this.epsilonMin, this.epsilon * this.epsilonDecay);
      }

      if (this.replayBuffer.length >= 64) {
        this.trainDQNBatch();
      }
    } else {
      this.trainA2CStep(state, action, reward, nextState, done);
    }
  }

  trainDQNBatch() {
    const n = this.replayBuffer.length;
    const { gW, gB } = this.onlineNet.createZeroGrads();
    let totalLoss = 0;

    for (let b = 0; b < this.batchSize; b++) {
      const idx = Math.floor(Math.random() * n);
      const tr = this.replayBuffer[idx];

      // Double DQN target: argmax from onlineNet, value from targetNet
      const nextOnlineQ = this.onlineNet.forward(tr.ns);
      let bestNextA = 0;
      for (let a = 1; a < this.actionSize; a++) {
        if (nextOnlineQ[a] > nextOnlineQ[bestNextA]) bestNextA = a;
      }
      const nextTargetQ = this.targetNet.forward(tr.ns);
      const targetVal = tr.d ? tr.r : tr.r + this.gamma * nextTargetQ[bestNextA];

      // Forward current state on onlineNet (sets cached activations for backprop)
      const qPred = this.onlineNet.forward(tr.s);
      const err = qPred[tr.a] - targetVal;

      // Smooth L1 (Huber) gradient
      const absErr = Math.abs(err);
      const loss = absErr < 1 ? 0.5 * err * err : absErr - 0.5;
      totalLoss += loss;

      const dOut = new Float32Array(this.actionSize);
      dOut[tr.a] = absErr < 1 ? err : Math.sign(err);
      this.onlineNet.accumulateGrads(dOut, gW, gB);
    }

    this.onlineNet.applyAdam(gW, gB, 1 / this.batchSize, 2.0);
    this.targetNet.copyFrom(this.onlineNet, this.tau);
    this.lastLoss = this.lastLoss * 0.9 + (totalLoss / this.batchSize) * 0.1;
  }

  trainA2CStep(state, action, reward, nextState, done) {
    const nextV = done ? 0 : this.criticNet.forward(nextState)[0];
    const currV = this.criticNet.forward(state)[0];
    const targetV = reward + this.gamma * nextV;
    const advantage = Math.max(-10, Math.min(10, targetV - currV));

    // Update Critic
    const criticGrads = this.criticNet.createZeroGrads();
    const dV = new Float32Array([currV - targetV]);
    this.criticNet.accumulateGrads(dV, criticGrads.gW, criticGrads.gB);
    this.criticNet.applyAdam(criticGrads.gW, criticGrads.gB, 1.0, 2.0);

    // Update Actor: policy gradient + entropy bonus
    const logits = this.actorNet.forward(state);
    const probs = this.softmax(logits);
    const actorGrads = this.actorNet.createZeroGrads();
    const dLogits = new Float32Array(this.actionSize);

    let entropy = 0;
    for (let i = 0; i < this.actionSize; i++) {
      const p = Math.max(1e-6, probs[i]);
      entropy -= p * Math.log(p);
    }

    const entCoef = 0.02;
    for (let i = 0; i < this.actionSize; i++) {
      const indicator = i === action ? 1 : 0;
      // Minimize -(log(pi(a))*A + entCoef*H(pi))
      const gradPG = (probs[i] - indicator) * advantage;
      const logP = Math.log(Math.max(1e-6, probs[i]));
      const gradEnt = entCoef * probs[i] * (logP + entropy);
      dLogits[i] = gradPG + gradEnt;
    }

    this.actorNet.accumulateGrads(dLogits, actorGrads.gW, actorGrads.gB);
    this.actorNet.applyAdam(actorGrads.gW, actorGrads.gB, 1.0, 2.0);

    this.lastLoss = this.lastLoss * 0.9 + Math.abs(advantage) * 0.1;
  }

  boostExploration() {
    this.epsilon = Math.max(this.epsilon, 0.45);
  }

  reset() {
    this.onlineNet = new DenseNet([16, 32, 24, 5], ['leaky_relu', 'leaky_relu', 'linear'], 0.0022);
    this.targetNet = new DenseNet([16, 32, 24, 5], ['leaky_relu', 'leaky_relu', 'linear'], 0.0022);
    this.targetNet.copyFrom(this.onlineNet, 1.0);
    this.actorNet = new DenseNet([16, 32, 24, 5], ['tanh', 'tanh', 'linear'], 0.0018);
    this.criticNet = new DenseNet([16, 32, 24, 1], ['tanh', 'tanh', 'linear'], 0.0028);
    this.replayBuffer = [];
    this.replayIdx = 0;
    this.epsilon = 0.95;
    this.totalSteps = 0;
    this.lastLoss = 0;
  }

  /**
   * Returns lightweight snapshot of the active policy network for canvas rendering
   */
  getVisualSnapshot() {
    const net = this.mode === 'dqn' ? this.onlineNet : this.actorNet;
    return {
      mode: this.mode,
      sizes: net.sizes,
      inputs: net.lastInputs,
      layerA: net.layerA,
      weights: net.weights,
      outputs: this.lastOutputs,
      probs: this.lastProbs,
      chosenAction: this.lastAction,
      isExploring: this.isExploring,
      value: this.lastValue,
    };
  }

  serialize() {
    return {
      version: 1,
      mode: this.mode,
      epsilon: this.epsilon,
      totalSteps: this.totalSteps,
      onlineNet: this.onlineNet.serialize(),
      actorNet: this.actorNet.serialize(),
      criticNet: this.criticNet.serialize(),
    };
  }

  deserialize(payload) {
    if (!payload || payload.version !== 1) return false;
    const ok1 = this.onlineNet.deserialize(payload.onlineNet);
    if (ok1) this.targetNet.copyFrom(this.onlineNet, 1.0);
    const ok2 = this.actorNet.deserialize(payload.actorNet);
    const ok3 = this.criticNet.deserialize(payload.criticNet);
    if (typeof payload.epsilon === 'number') this.epsilon = payload.epsilon;
    if (typeof payload.totalSteps === 'number') this.totalSteps = payload.totalSteps;
    if (payload.mode === 'dqn' || payload.mode === 'a2c') this.mode = payload.mode;
    return ok1 && ok2 && ok3;
  }
}
