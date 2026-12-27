// SPDX-License-Identifier: AGPL-3.0-or-later
/**
 * AYNI — Processeur AudioWorklet ITU-R BS.1770-4 / EBU R128 (-14 LUFS) & Limiteur Confort
 * Licence : GNU AGPL-3.0-or-later — Collectif AYNI (contact@ayni.audio)
 *
 * Implémente sur le thread audio temps réel :
 * 1. Filtre de pondération K (ITU-R BS.1770-4 : pré-filtre shelving haute fréquence + passe-haut RLB 38 Hz)
 *    calculé analytiquement pour la fréquence d'échantillonnage courante `sampleRate`.
 * 2. Intégrateur d'intensité sonore momentanée (fenêtre glissante 400 ms) exprimée en LUFS.
 * 3. Régulation douce AGC bornée + limiteur de crête (-1.0 dBTP) sans empoisonnement NaN.
 */

class AyniEbuR128Processor extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [
      {
        name: 'targetLufs',
        defaultValue: -14.0,
        minValue: -24.0,
        maxValue: -9.0,
        automationRate: 'k-rate',
      },
    ];
  }

  constructor() {
    super();
    this.fs = Math.max(8000, Number.isFinite(sampleRate) ? sampleRate : 48000);
    this._initKWeightingCoeffs(this.fs);

    this.shelfState = [
      { x1: 0, x2: 0, y1: 0, y2: 0 },
      { x1: 0, x2: 0, y1: 0, y2: 0 },
    ];
    this.rlbState = [
      { x1: 0, x2: 0, y1: 0, y2: 0 },
      { x1: 0, x2: 0, y1: 0, y2: 0 },
    ];

    this.blocksIn400ms = Math.max(4, Math.round((0.4 * this.fs) / 128));
    this.energyRing = new Float32Array(this.blocksIn400ms);
    this.ringIdx = 0;
    this.ringSum = 0.0;
    this.ringFilled = 0;

    this.currentGain = 1.0;
    this.framesSinceReport = 0;
    this.reportIntervalFrames = Math.round(0.25 * this.fs);
  }

  _initKWeightingCoeffs(fs) {
    const safeFs = Math.max(8000, fs);
    const f0 = Math.min(1681.974450955533, 0.45 * safeFs);
    const G = 3.999843853973347;
    const Q = 0.7071752369554196;
    const K = Math.tan((Math.PI * f0) / safeFs);
    const Vh = Math.pow(10.0, G / 20.0);
    const Vb = Math.pow(Vh, 0.4996667741545416);
    const a0 = 1.0 + K / Q + K * K;
    this.sB0 = (Vh + (Vb * K) / Q + K * K) / a0;
    this.sB1 = (2.0 * (K * K - Vh)) / a0;
    this.sB2 = (Vh - (Vb * K) / Q + K * K) / a0;
    this.sA1 = (2.0 * (K * K - 1.0)) / a0;
    this.sA2 = (1.0 - K / Q + K * K) / a0;

    const f1 = 38.13547087602444;
    const Q1 = 0.5003270373238773;
    const K1 = Math.tan((Math.PI * f1) / safeFs);
    const rA0 = 1.0 + K1 / Q1 + K1 * K1;
    this.rB0 = 1.0 / rA0;
    this.rB1 = -2.0 / rA0;
    this.rB2 = 1.0 / rA0;
    this.rA1 = (2.0 * (K1 * K1 - 1.0)) / rA0;
    this.rA2 = (1.0 - K1 / Q1 + K1 * K1) / rA0;
  }

  _filterK(sample, ch) {
    const st1 = this.shelfState[ch];
    const y1 =
      this.sB0 * sample +
      this.sB1 * st1.x1 +
      this.sB2 * st1.x2 -
      this.sA1 * st1.y1 -
      this.sA2 * st1.y2;
    st1.x2 = st1.x1;
    st1.x1 = sample;
    st1.y2 = st1.y1;
    st1.y1 = Number.isFinite(y1) ? y1 : 0.0;

    const st2 = this.rlbState[ch];
    const y2 =
      this.rB0 * st1.y1 +
      this.rB1 * st2.x1 +
      this.rB2 * st2.x2 -
      this.rA1 * st2.y1 -
      this.rA2 * st2.y2;
    st2.x2 = st2.x1;
    st2.x1 = st1.y1;
    st2.y2 = st2.y1;
    st2.y1 = Number.isFinite(y2) ? y2 : 0.0;
    return st2.y1;
  }

  process(inputs, outputs, parameters) {
    const input = inputs[0];
    const output = outputs[0];
    if (!input || input.length === 0 || !output || output.length === 0) {
      return true;
    }

    const numCh = Math.min(input.length, output.length, 2);
    if (numCh === 0 || !input[0] || input[0].length === 0) {
      return true;
    }
    const nFrames = input[0].length;
    const rawTarget = parameters.targetLufs[0];
    const targetLufs = Number.isFinite(rawTarget) ? Math.max(-24.0, Math.min(-9.0, rawTarget)) : -14.0;

    let blockEnergy = 0.0;
    for (let ch = 0; ch < numCh; ch++) {
      const inCh = input[ch];
      if (!inCh || inCh.length === 0) continue;
      let chSq = 0.0;
      for (let i = 0; i < nFrames; i++) {
        const sIn = Number.isFinite(inCh[i]) ? inCh[i] : 0.0;
        const kw = this._filterK(sIn, ch);
        chSq += kw * kw;
      }
      blockEnergy += chSq / nFrames;
    }
    if (!Number.isFinite(blockEnergy) || blockEnergy < 0.0) {
      blockEnergy = 0.0;
    }

    this.ringSum = Math.max(0.0, this.ringSum - this.energyRing[this.ringIdx]);
    this.energyRing[this.ringIdx] = blockEnergy;
    this.ringSum += blockEnergy;
    this.ringIdx = (this.ringIdx + 1) % this.blocksIn400ms;
    if (this.ringFilled < this.blocksIn400ms) this.ringFilled++;

    const meanEnergy = Math.max(1e-12, this.ringSum / this.ringFilled);
    const momentaryLufs = -0.691 + 10.0 * Math.log10(meanEnergy);

    let desiredGain = 1.0;
    if (momentaryLufs > -55.0) {
      const diffDb = Math.max(-9.0, Math.min(4.5, targetLufs - momentaryLufs));
      desiredGain = Math.pow(10.0, diffDb / 20.0);
    }

    const ceiling = 0.891250938; // -1.0 dBTP
    const smoothCoeff = desiredGain < this.currentGain ? 0.08 : 0.015;
    this.currentGain += smoothCoeff * (desiredGain - this.currentGain);
    if (!Number.isFinite(this.currentGain)) this.currentGain = 1.0;

    let peakAfterGain = 0.0;
    for (let ch = 0; ch < numCh; ch++) {
      const inCh = input[ch];
      const outCh = output[ch];
      if (!inCh || !outCh) continue;
      for (let i = 0; i < nFrames; i++) {
        const sIn = Number.isFinite(inCh[i]) ? inCh[i] : 0.0;
        let s = sIn * this.currentGain;
        if (Math.abs(s) > ceiling * 0.85) {
          s = ceiling * Math.tanh(s / ceiling);
        }
        if (Math.abs(s) > peakAfterGain) peakAfterGain = Math.abs(s);
        outCh[i] = s;
      }
    }

    this.framesSinceReport += nFrames;
    if (this.framesSinceReport >= this.reportIntervalFrames) {
      this.framesSinceReport = 0;
      const truePeakDb = peakAfterGain > 1e-6 ? 20.0 * Math.log10(peakAfterGain) : -96.0;
      this.port.postMessage({
        momentaryLufs: Math.round(momentaryLufs * 10) / 10,
        truePeakDb: Math.round(truePeakDb * 10) / 10,
        gainDb: Math.round(20.0 * Math.log10(Math.max(1e-4, this.currentGain)) * 10) / 10,
      });
    }

    return true;
  }
}

registerProcessor('ayni-ebu-r128-processor', AyniEbuR128Processor);
