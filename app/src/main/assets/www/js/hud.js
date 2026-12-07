import { ACTION_LABELS, INPUT_LABELS } from './brain.js';

export class BrainHUD {
  constructor(netCanvas, chartCanvas) {
    this.netCanvas = netCanvas;
    this.netCtx = netCanvas.getContext('2d');
    this.chartCanvas = chartCanvas;
    this.chartCtx = chartCanvas.getContext('2d');
  }

  resizeCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return false;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(rect.width * dpr);
    const targetH = Math.round(rect.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    return { w: rect.width, h: rect.height, dpr };
  }

  drawNetwork(snapshot) {
    const dims = this.resizeCanvas(this.netCanvas);
    if (!dims) return;

    const { w, h, dpr } = dims;
    const ctx = this.netCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const { sizes, inputs, layerA, weights, outputs, probs, chosenAction, isExploring } = snapshot;

    // Layout columns: Input(16) -> H1(sampled 16 of 32 for clean readability) -> H2(sampled 12 of 24) -> Out(5)
    // Wait: drawing 16 -> 16 -> 12 -> 5 preserves exact visual clarity while reading true activations/weights!
    const layerConfig = [
      { count: sizes[0], step: 1, acts: inputs },
      { count: 16, step: 2, acts: layerA[0] },
      { count: 12, step: 2, acts: layerA[1] },
      { count: sizes[3], step: 1, acts: probs },
    ];

    const leftPad = 56;
    const rightPad = 76;
    const usableW = Math.max(80, w - leftPad - rightPad);
    const colX = layerConfig.map((_, idx) => leftPad + (usableW * idx) / (layerConfig.length - 1));

    const positions = layerConfig.map((cfg, colIdx) => {
      const pts = [];
      const topPad = 12;
      const botPad = 12;
      const usableH = Math.max(40, h - topPad - botPad);
      for (let i = 0; i < cfg.count; i++) {
        const y = cfg.count === 1 ? h / 2 : topPad + (usableH * i) / (cfg.count - 1);
        pts.push({ x: colX[colIdx], y, realIdx: i * cfg.step });
      }
      return pts;
    });

    // Draw synaptic weights between visual layers
    ctx.lineWidth = 0.85;
    for (let l = 0; l < layerConfig.length - 1; l++) {
      const fromPts = positions[l];
      const toPts = positions[l + 1];
      const W = weights[l];
      const inDim = sizes[l];
      const fromActs = layerConfig[l].acts;

      for (let j = 0; j < toPts.length; j++) {
        const rJ = toPts[j].realIdx;
        for (let i = 0; i < fromPts.length; i++) {
          const rI = fromPts[i].realIdx;
          const weight = W[rJ * inDim + rI];
          const mag = Math.abs(weight);
          if (mag < 0.14) continue; // prune tiny weights for clean visualization

          const act = Math.abs(fromActs[rI] || 0);
          const alpha = Math.min(0.75, 0.08 + mag * 0.28 + act * 0.25);
          ctx.strokeStyle = weight >= 0
            ? `rgba(34, 211, 238, ${alpha.toFixed(2)})`
            : `rgba(251, 113, 133, ${alpha.toFixed(2)})`;
          ctx.lineWidth = Math.min(2.0, 0.45 + mag * 0.85);

          ctx.beginPath();
          ctx.moveTo(fromPts[i].x, fromPts[i].y);
          ctx.lineTo(toPts[j].x, toPts[j].y);
          ctx.stroke();
        }
      }
    }

    // Draw nodes & labels
    ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textBaseline = 'middle';

    for (let l = 0; l < positions.length; l++) {
      const pts = positions[l];
      const acts = layerConfig[l].acts;

      for (let i = 0; i < pts.length; i++) {
        const { x, y, realIdx } = pts[i];
        const val = acts[realIdx] || 0;
        const norm = Math.min(1, Math.abs(val));

        let fill = `rgba(56, 189, 248, ${(0.25 + norm * 0.75).toFixed(2)})`;
        if (val < -0.05) {
          fill = `rgba(251, 113, 133, ${(0.25 + norm * 0.75).toFixed(2)})`;
        }

        let r = l === 3 ? 5.2 : l === 0 ? 3.2 : 3.4;
        if (l === 3 && i === chosenAction) {
          r = 6.5;
          fill = isExploring ? '#fbbf24' : '#34d399';
        }

        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = l === 3 && i === chosenAction ? '#ffffff' : 'rgba(255,255,255,0.28)';
        ctx.lineWidth = l === 3 && i === chosenAction ? 1.5 : 0.75;
        ctx.stroke();

        // Input labels on left
        if (l === 0) {
          ctx.fillStyle = 'rgba(203, 213, 225, 0.85)';
          ctx.textAlign = 'right';
          ctx.fillText(INPUT_LABELS[i], x - 6, y);
        }

        // Action labels + live Q/P value on right
        if (l === 3) {
          const isChosen = i === chosenAction;
          ctx.fillStyle = isChosen ? '#ffffff' : 'rgba(203, 213, 225, 0.78)';
          ctx.textAlign = 'left';
          const qStr = outputs[i].toFixed(1);
          ctx.fillText(`${ACTION_LABELS[i]} ${qStr}`, x + 9, y);
        }
      }
    }
  }

  drawRewardChart(history) {
    const dims = this.resizeCanvas(this.chartCanvas);
    if (!dims) return;

    const { w, h, dpr } = dims;
    const ctx = this.chartCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (history.length < 2) {
      ctx.fillStyle = 'rgba(148, 163, 184, 0.7)';
      ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('Training Episode 1... reward curve appears after Episode 2', w / 2, h / 2);
      return;
    }

    let minR = Infinity;
    let maxR = -Infinity;
    for (const r of history) {
      if (r < minR) minR = r;
      if (r > maxR) maxR = r;
    }
    minR = Math.min(minR, -5);
    maxR = Math.max(maxR, 10);
    const span = Math.max(1, maxR - minR);

    const padL = 32;
    const padR = 8;
    const padT = 8;
    const padB = 12;
    const uw = w - padL - padR;
    const uh = h - padT - padB;

    const toY = (val) => padT + uh - ((val - minR) / span) * uh;
    const toX = (idx) => padL + (idx / (history.length - 1)) * uw;

    // Zero baseline
    const y0 = toY(0);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, y0);
    ctx.lineTo(w - padR, y0);
    ctx.stroke();
    ctx.setLineDash([]);

    // Axis labels
    ctx.fillStyle = 'rgba(148, 163, 184, 0.8)';
    ctx.font = '9px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(Math.round(maxR).toString(), padL - 4, padT + 4);
    ctx.fillText(Math.round(minR).toString(), padL - 4, h - padB);

    // Raw episode rewards
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let i = 0; i < history.length; i++) {
      const x = toX(i);
      const y = toY(history[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Moving average (window = 6)
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    for (let i = 0; i < history.length; i++) {
      const start = Math.max(0, i - 5);
      let sum = 0;
      for (let k = start; k <= i; k++) sum += history[k];
      const avg = sum / (i - start + 1);
      const x = toX(i);
      const y = toY(avg);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}
