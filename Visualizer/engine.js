/* engine.js — NeuroLab DSP Engine v4.0 (no DOM, no Chart.js) */
(function (global) {
  "use strict";

  // ═══════════════════════════════════════════════════════════════
  //  FFT  — Cooley–Tukey in-place (power-of-2)
  // ═══════════════════════════════════════════════════════════════
  function fft(re, im) {
    const n = re.length;
    if (n <= 1) return;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        [re[i], re[j]] = [re[j], re[i]];
        [im[i], im[j]] = [im[j], im[i]];
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2 * Math.PI) / len;
      const wRe = Math.cos(ang), wIm = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let curRe = 1, curIm = 0;
        for (let j = 0; j < len / 2; j++) {
          const uR = re[i + j], uI = im[i + j];
          const vR = re[i + j + len / 2] * curRe - im[i + j + len / 2] * curIm;
          const vI = re[i + j + len / 2] * curIm + im[i + j + len / 2] * curRe;
          re[i + j] = uR + vR; im[i + j] = uI + vI;
          re[i + j + len / 2] = uR - vR; im[i + j + len / 2] = uI - vI;
          const nr = curRe * wRe - curIm * wIm;
          curIm = curRe * wIm + curIm * wRe;
          curRe = nr;
        }
      }
    }
  }

  // ═══════════════════════════════════════════════════════════════
  //  WINDOWING
  // ═══════════════════════════════════════════════════════════════
  function hannWindow(n) {
    const w = new Float64Array(n);
    for (let i = 0; i < n; i++) w[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / (n - 1)));
    return w;
  }

  // ═══════════════════════════════════════════════════════════════
  //  FFT SPECTRUM  (Hann-windowed, single-shot)
  // ═══════════════════════════════════════════════════════════════
  function computeSpectrum(signal, fs) {
    let n = 1;
    while (n < signal.length) n <<= 1;
    n = Math.min(n, 32768);
    const re = new Float64Array(n);
    const im = new Float64Array(n);
    const win = hannWindow(n);
    for (let i = 0; i < n; i++) re[i] = (i < signal.length ? signal[i] : 0) * win[i];
    fft(re, im);
    const mag = new Float64Array(n / 2);
    const freqs = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) {
      mag[i] = Math.sqrt(re[i] * re[i] + im[i] * im[i]) / (n / 2);
      freqs[i] = (i * fs) / n;
    }
    return { mag, freqs };
  }

  // ═══════════════════════════════════════════════════════════════
  //  WELCH PSD  — averaged periodogram
  // ═══════════════════════════════════════════════════════════════
  function welchPSD(signal, fs, winSize) {
    winSize = winSize || 1024;
    let n = 1;
    while (n < winSize) n <<= 1;
    winSize = n;
    const hop = Math.floor(winSize / 2);
    const win = hannWindow(winSize);
    const psd = new Float64Array(winSize / 2);
    const freqs = new Float64Array(winSize / 2);
    let count = 0;
    let start = 0;
    while (start + winSize <= signal.length) {
      const re = new Float64Array(winSize);
      const im = new Float64Array(winSize);
      let wsum = 0;
      for (let i = 0; i < winSize; i++) {
        re[i] = signal[start + i] * win[i];
        wsum += win[i] * win[i];
      }
      fft(re, im);
      for (let i = 0; i < winSize / 2; i++) {
        psd[i] += (re[i] * re[i] + im[i] * im[i]) / (fs * wsum);
      }
      count++;
      start += hop;
    }
    if (count === 0) return computeSpectrum(signal, fs); // fallback
    for (let i = 0; i < winSize / 2; i++) {
      psd[i] /= count;
      freqs[i] = (i * fs) / winSize;
    }
    // Convert to dB magnitude for charting
    const mag = new Float64Array(winSize / 2);
    for (let i = 0; i < winSize / 2; i++) mag[i] = Math.sqrt(psd[i]);
    return { mag, freqs, psd };
  }

  // ═══════════════════════════════════════════════════════════════
  //  SPECTROGRAM  — Short-Time FFT matrix
  // ═══════════════════════════════════════════════════════════════
  function computeSpectrogram(signal, fs, winSize, hopSize) {
    winSize = winSize || 256;
    let n = 1;
    while (n < winSize) n <<= 1;
    winSize = n;
    hopSize = hopSize || Math.floor(winSize / 4);
    const win = hannWindow(winSize);
    const frames = [];
    const times = [];
    let start = 0;
    while (start + winSize <= signal.length) {
      const re = new Float64Array(winSize);
      const im = new Float64Array(winSize);
      for (let i = 0; i < winSize; i++) re[i] = signal[start + i] * win[i];
      fft(re, im);
      const frame = new Float64Array(winSize / 2);
      for (let i = 0; i < winSize / 2; i++) {
        frame[i] = Math.sqrt(re[i] * re[i] + im[i] * im[i]) / winSize;
      }
      frames.push(frame);
      times.push((start + winSize / 2) / fs);
      start += hopSize;
    }
    const freqs = new Float64Array(winSize / 2);
    for (let i = 0; i < winSize / 2; i++) freqs[i] = (i * fs) / winSize;
    return { frames, times, freqs, winSize, hopSize };
  }

  // ═══════════════════════════════════════════════════════════════
  //  BAND POWER
  // ═══════════════════════════════════════════════════════════════
  const EEG_BANDS = {
    delta: [0.5, 4],
    theta: [4, 8],
    alpha: [8, 13],
    beta: [13, 30],
    gamma: [30, 100],
  };

  function bandPower(signal, fs, bands) {
    bands = bands || EEG_BANDS;
    const { psd, freqs } = welchPSD(signal, fs, Math.min(signal.length, 2048));
    const result = {};
    let totalPower = 0;
    const df = freqs[1] - freqs[0];

    // Total power (0.5 Hz to Nyquist)
    for (let i = 0; i < freqs.length; i++) {
      if (freqs[i] >= 0.5) totalPower += (psd[i] || 0) * df;
    }

    for (const [name, [flo, fhi]] of Object.entries(bands)) {
      let bp = 0;
      for (let i = 0; i < freqs.length; i++) {
        if (freqs[i] >= flo && freqs[i] < fhi) bp += (psd[i] || 0) * df;
      }
      result[name] = { absolute: bp, relative: totalPower > 0 ? bp / totalPower : 0 };
    }
    result._total = totalPower;
    return result;
  }

  // ═══════════════════════════════════════════════════════════════
  //  RMS ENVELOPE
  // ═══════════════════════════════════════════════════════════════
  function rmsEnvelope(signal, windowSamples) {
    windowSamples = Math.max(2, windowSamples | 0);
    const out = new Float64Array(signal.length);
    // Running sum of squares
    let sumSq = 0;
    for (let i = 0; i < signal.length; i++) {
      sumSq += signal[i] * signal[i];
      if (i >= windowSamples) sumSq -= signal[i - windowSamples] * signal[i - windowSamples];
      const w = Math.min(i + 1, windowSamples);
      out[i] = Math.sqrt(sumSq / w);
    }
    return out;
  }

  // ═══════════════════════════════════════════════════════════════
  //  R-PEAK DETECTION  (Pan–Tompkins simplified)
  // ═══════════════════════════════════════════════════════════════
  function detectRPeaks(signal, fs) {
    const n = signal.length;
    if (n < 10) return { peaks: [], bpm: 0, hrv: 0, rr: [] };

    // 1) Band-pass  5–15 Hz (approximate via difference of MAs)
    const winLo = Math.round(0.12 * fs); // ~120ms → low-freq baseline
    const winHi = Math.round(0.04 * fs); // ~40ms  → high-freq MA

    const lo = movingAverage(signal, winLo);
    const hi = movingAverage(signal, winHi);
    const diff = new Float64Array(n);
    for (let i = 0; i < n; i++) diff[i] = hi[i] - lo[i];

    // 2) Square
    const sq = new Float64Array(n);
    for (let i = 0; i < n; i++) sq[i] = diff[i] * diff[i];

    // 3) Integration window 150ms
    const intWin = Math.round(0.15 * fs);
    const integrated = movingAverage(sq, intWin);

    // 4) Adaptive threshold (mean * 0.5)
    let sum = 0; for (const v of integrated) sum += v;
    let threshold = (sum / n) * 0.5;

    // 5) Find peaks: must be above threshold and local max in 200ms window
    const refractorySamples = Math.round(0.2 * fs);
    const peaks = [];
    let lastPeak = -refractorySamples;

    for (let i = 1; i < n - 1; i++) {
      if (integrated[i] > threshold &&
        integrated[i] > integrated[i - 1] &&
        integrated[i] > integrated[i + 1] &&
        (i - lastPeak) > refractorySamples) {
        // Refine: find max of original signal in ±50ms window
        const lo2 = Math.max(0, i - Math.round(0.05 * fs));
        const hi2 = Math.min(n - 1, i + Math.round(0.05 * fs));
        let maxIdx = lo2;
        for (let j = lo2; j <= hi2; j++) {
          if (Math.abs(signal[j]) > Math.abs(signal[maxIdx])) maxIdx = j;
        }
        peaks.push(maxIdx);
        lastPeak = maxIdx;
      }
    }

    // 6) HRV and BPM from RR intervals
    const rr = [];
    for (let i = 1; i < peaks.length; i++) {
      rr.push((peaks[i] - peaks[i - 1]) / fs * 1000); // ms
    }
    const bpm = rr.length > 0 ? 60000 / (rr.reduce((a, b) => a + b, 0) / rr.length) : 0;

    // RMSSD (HRV)
    let rmssd = 0;
    if (rr.length > 1) {
      let ssd = 0;
      for (let i = 1; i < rr.length; i++) ssd += (rr[i] - rr[i - 1]) ** 2;
      rmssd = Math.sqrt(ssd / (rr.length - 1));
    }

    return { peaks, bpm, hrv: rmssd, rr };
  }

  // ═══════════════════════════════════════════════════════════════
  //  LTTB DOWNSAMPLE  (Largest Triangle Three Buckets)
  // ═══════════════════════════════════════════════════════════════
  function lttbDownsample(data, threshold) {
    const n = data.length;
    if (threshold >= n || threshold <= 2) return data;

    const sampled = new Float64Array(threshold);
    const sampledIdx = new Int32Array(threshold);

    // Always include first and last
    sampled[0] = data[0];
    sampledIdx[0] = 0;
    sampled[threshold - 1] = data[n - 1];
    sampledIdx[threshold - 1] = n - 1;

    const bucketSize = (n - 2) / (threshold - 2);
    let a = 0;

    for (let i = 0; i < threshold - 2; i++) {
      const avgRangeStart = Math.floor((i + 1) * bucketSize) + 1;
      const avgRangeEnd = Math.min(Math.floor((i + 2) * bucketSize) + 1, n);
      let avgX = 0, avgY = 0;
      const avgCount = avgRangeEnd - avgRangeStart;
      for (let j = avgRangeStart; j < avgRangeEnd; j++) { avgX += j; avgY += data[j]; }
      avgX /= avgCount; avgY /= avgCount;

      const rangeStart = Math.floor(i * bucketSize) + 1;
      const rangeEnd = Math.min(Math.floor((i + 1) * bucketSize) + 1, n);

      let maxArea = -1, nextA = rangeStart;
      for (let j = rangeStart; j < rangeEnd; j++) {
        const area = Math.abs((a - avgX) * (data[j] - data[a]) - (a - j) * (avgY - data[a]));
        if (area > maxArea) { maxArea = area; nextA = j; }
      }
      sampled[i + 1] = data[nextA];
      sampledIdx[i + 1] = nextA;
      a = nextA;
    }
    return { sampled, sampledIdx };
  }

  // ═══════════════════════════════════════════════════════════════
  //  FILTERS
  // ═══════════════════════════════════════════════════════════════
  function movingAverage(data, w) {
    if (w <= 1) return new Float64Array(data);
    const out = new Float64Array(data.length);
    let sum = 0;
    for (let i = 0; i < data.length; i++) {
      sum += data[i];
      if (i >= w) sum -= data[i - w];
      out[i] = sum / Math.min(i + 1, w);
    }
    return out;
  }

  function butterworthLP(fc, fs, order) {
    const sections = [];
    const numSections = Math.ceil(order / 2);
    const wc = Math.tan(Math.PI * fc / fs);
    for (let k = 1; k <= numSections; k++) {
      if (order % 2 === 1 && k === numSections) {
        const b0 = wc / (1 + wc), b1 = b0, a1 = -(1 - wc) / (1 + wc);
        sections.push({ b0, b1, b2: 0, a1, a2: 0, order1: true });
      } else {
        const theta = Math.PI * (2 * k - 1) / (2 * order);
        const Q = 1 / (2 * Math.cos(theta));
        const denom = 1 + wc / Q + wc * wc;
        const b0 = (wc * wc) / denom, b1 = 2 * b0, b2 = b0;
        const a1 = 2 * (wc * wc - 1) / denom;
        const a2 = (1 - wc / Q + wc * wc) / denom;
        sections.push({ b0, b1, b2, a1, a2, order1: false });
      }
    }
    return sections;
  }

  function butterworthHP(fc, fs, order) {
    const sections = [];
    const numSections = Math.ceil(order / 2);
    const wc = Math.tan(Math.PI * fc / fs);
    for (let k = 1; k <= numSections; k++) {
      if (order % 2 === 1 && k === numSections) {
        const b0 = 1 / (1 + wc), b1 = -b0, a1 = (wc - 1) / (wc + 1);
        sections.push({ b0, b1, b2: 0, a1, a2: 0, order1: true });
      } else {
        const theta = Math.PI * (2 * k - 1) / (2 * order);
        const Q = 1 / (2 * Math.cos(theta));
        const denom = 1 + wc / Q + wc * wc;
        const b0 = 1 / denom, b1 = -2 / denom, b2 = b0;
        const a1 = 2 * (wc * wc - 1) / denom;
        const a2 = (1 - wc / Q + wc * wc) / denom;
        sections.push({ b0, b1, b2, a1, a2, order1: false });
      }
    }
    return sections;
  }

  function applyBiquadCascade(data, sections) {
    let out = new Float64Array(data);
    for (const s of sections) {
      const buf = new Float64Array(out.length);
      let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
      if (s.order1) {
        for (let i = 0; i < out.length; i++) {
          const x0 = out[i];
          const y0 = s.b0 * x0 + s.b1 * x1 - s.a1 * y1;
          buf[i] = y0; x1 = x0; y1 = y0;
        }
      } else {
        for (let i = 0; i < out.length; i++) {
          const x0 = out[i];
          const y0 = s.b0 * x0 + s.b1 * x1 + s.b2 * x2 - s.a1 * y1 - s.a2 * y2;
          buf[i] = y0; x2 = x1; x1 = x0; y2 = y1; y1 = y0;
        }
      }
      out = buf;
    }
    return out;
  }

  // Zero-phase (forward + backward) IIR
  function applyBiquadZeroPhase(data, sections) {
    const forward = applyBiquadCascade(data, sections);
    const reversed = forward.slice().reverse();
    const back = applyBiquadCascade(reversed, sections);
    return back.reverse();
  }

  class NotchFilter {
    constructor(f0, fs, Q) {
      const w0 = 2 * Math.PI * f0 / fs;
      const alpha = Math.sin(w0) / (2 * Q);
      const a0 = 1 + alpha;
      this.b0 = 1 / a0;
      this.b1 = (-2 * Math.cos(w0)) / a0;
      this.b2 = 1 / a0;
      this.a1 = (-2 * Math.cos(w0)) / a0;
      this.a2 = (1 - alpha) / a0;
      this.x1 = this.x2 = this.y1 = this.y2 = 0;
    }
    process(x0) {
      const y0 = this.b0 * x0 + this.b1 * this.x1 + this.b2 * this.x2
        - this.a1 * this.y1 - this.a2 * this.y2;
      this.x2 = this.x1; this.x1 = x0;
      this.y2 = this.y1; this.y1 = y0;
      return y0;
    }
    static apply(data, f0, fs, Q, passes = 1) {
      let arr = new Float64Array(data);
      for (let p = 0; p < passes; p++) {
        const f = new NotchFilter(f0, fs, Q);
        for (let i = 0; i < arr.length; i++) arr[i] = f.process(arr[i]);
      }
      return arr;
    }
  }

  function detrend(data, mode) {
    const out = new Float64Array(data);
    if (mode === "mean") {
      let sum = 0; for (const v of out) sum += v;
      const m = sum / out.length;
      for (let i = 0; i < out.length; i++) out[i] -= m;
    } else if (mode === "linear") {
      const n = out.length, xm = (n - 1) / 2;
      let ym = 0, ssxx = 0, ssxy = 0;
      for (let i = 0; i < n; i++) ym += out[i] / n;
      for (let i = 0; i < n; i++) {
        const dx = i - xm; ssxx += dx * dx; ssxy += dx * (out[i] - ym);
      }
      const slope = ssxy / ssxx, intercept = ym - slope * xm;
      for (let i = 0; i < n; i++) out[i] -= slope * i + intercept;
    } else if (mode === "median") {
      const tmp = Array.from(out).sort((a, b) => a - b);
      const med = tmp[Math.floor(tmp.length / 2)];
      for (let i = 0; i < out.length; i++) out[i] -= med;
    }
    return out;
  }

  // ═══════════════════════════════════════════════════════════════
  //  METRICS
  // ═══════════════════════════════════════════════════════════════
  function calcStats(arr) {
    const n = arr.length;
    let min = Infinity, max = -Infinity, sum = 0, sum2 = 0;
    for (const v of arr) {
      if (v < min) min = v; if (v > max) max = v;
      sum += v; sum2 += v * v;
    }
    const mean = sum / n;
    const std = Math.sqrt(Math.max(0, sum2 / n - mean * mean));
    const rms = Math.sqrt(sum2 / n);
    // Percentiles
    const sorted = Array.from(arr).sort((a, b) => a - b);
    const p25 = sorted[Math.floor(n * 0.25)];
    const p75 = sorted[Math.floor(n * 0.75)];
    const p50 = sorted[Math.floor(n * 0.50)];
    return { min, max, mean, std, rms, n, p25, p50, p75 };
  }

  function calcSNR(rawArr, filtArr) {
    const noise = new Float64Array(rawArr.length);
    for (let i = 0; i < rawArr.length; i++) noise[i] = rawArr[i] - filtArr[i];
    const sRMS = calcStats(filtArr).rms;
    const nRMS = calcStats(noise).rms;
    if (nRMS < 1e-10) return 99;
    return 20 * Math.log10(sRMS / nRMS);
  }

  // ═══════════════════════════════════════════════════════════════
  //  SIGNAL QUALITY  (per-channel quality score 0–100)
  // ═══════════════════════════════════════════════════════════════
  function signalQuality(signal, fs) {
    if (!signal || signal.length < 10) return { score: 0, details: {} };

    // 1. Line noise (50/60 Hz)
    const { mag, freqs } = computeSpectrum(signal, fs);
    let totalPower = 0, linePower = 0;
    for (let i = 0; i < mag.length; i++) {
      totalPower += mag[i] * mag[i];
      if ((freqs[i] >= 49 && freqs[i] <= 51) || (freqs[i] >= 59 && freqs[i] <= 61)) {
        linePower += mag[i] * mag[i];
      }
    }
    const lineNoiseRatio = totalPower > 0 ? linePower / totalPower : 0;

    // 2. Baseline drift (power below 0.5 Hz)
    let driftPower = 0;
    for (let i = 0; i < mag.length; i++) {
      if (freqs[i] < 0.5) driftPower += mag[i] * mag[i];
    }
    const driftRatio = totalPower > 0 ? driftPower / totalPower : 0;

    // 3. Saturation detection (clipping)
    const stats = calcStats(signal);
    const range = stats.max - stats.min;
    let clipCount = 0;
    const clipThresh = stats.min + range * 0.001;
    const clipThreshHi = stats.max - range * 0.001;
    for (let i = 0; i < signal.length; i++) {
      if (signal[i] <= clipThresh || signal[i] >= clipThreshHi) clipCount++;
    }
    const clipRatio = clipCount / signal.length;

    // Composite score
    const lineScore = Math.max(0, 1 - lineNoiseRatio * 20) * 40;
    const driftScore = Math.max(0, 1 - driftRatio * 10) * 30;
    const clipScore = Math.max(0, 1 - clipRatio * 5) * 30;
    const score = Math.round(lineScore + driftScore + clipScore);

    return {
      score: Math.max(0, Math.min(100, score)),
      details: { lineNoiseRatio, driftRatio, clipRatio }
    };
  }

  // ═══════════════════════════════════════════════════════════════
  //  WAV EXPORT  (16-bit PCM, multichannel)
  // ═══════════════════════════════════════════════════════════════
  function encodeWav(signals, fs) {
    // Accept single signal (Float64Array) or array of signals for multichannel
    const channels = Array.isArray(signals) ? signals : [signals];
    const numChannels = channels.length;
    const numSamples = channels[0].length;
    const bitsPerSample = 16;
    const byteRate = fs * numChannels * bitsPerSample / 8;
    const blockAlign = numChannels * bitsPerSample / 8;
    const dataSize = numSamples * blockAlign;
    const buf = new ArrayBuffer(44 + dataSize);
    const view = new DataView(buf);
    const write = (pos, str) => { for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i)); };
    write(0, 'RIFF'); view.setUint32(4, 36 + dataSize, true);
    write(8, 'WAVE'); write(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, numChannels, true);
    view.setUint32(24, fs, true);
    view.setUint32(28, byteRate, true);
    view.setUint16(32, blockAlign, true);
    view.setUint16(34, bitsPerSample, true);
    write(36, 'data'); view.setUint32(40, dataSize, true);

    // Find global max across all channels for normalisation
    let mx = 0;
    for (const ch of channels) {
      for (const v of ch) { const a = Math.abs(v); if (a > mx) mx = a; }
    }
    const scale = mx > 0 ? 32767 / mx : 1;

    // Write interleaved samples
    for (let i = 0; i < numSamples; i++) {
      for (let c = 0; c < numChannels; c++) {
        const val = channels[c] ? channels[c][i] || 0 : 0;
        view.setInt16(44 + (i * numChannels + c) * 2,
          Math.max(-32768, Math.min(32767, Math.round(val * scale))), true);
      }
    }
    return buf;
  }

  // ═══════════════════════════════════════════════════════════════
  //  CSV PARSING + Fs ESTIMATION  (v4: Multichannel)
  // ═══════════════════════════════════════════════════════════════
  const STD_RATES = [
    // Biosignal sampling rates
    50, 100, 128, 200, 250, 256, 500, 512,
    1000, 1024, 1250, 2000, 2048, 4000, 4096, 5000,
    // Audio sampling rates
    8000, 10000, 12000, 16000, 20000, 22050,
    44100, 48000, 96000, 192000,
  ];

  function snapToStandardRate(fs) {
    let best = STD_RATES[0];
    for (const r of STD_RATES) if (Math.abs(r - fs) < Math.abs(best - fs)) best = r;
    return { snapped: best, relErr: Math.abs(best - fs) / fs };
  }

  function parseSignal(text) {
    // Normalise line endings
    const allLines = text.trim().replace(/\r\n/g, "\n").replace(/\r/g, "\n")
      .split("\n").filter(l => l.trim() && !l.startsWith("#") && !l.startsWith("%"));
    if (allLines.length === 0) throw new Error("No rows found");

    // Detect separator: use whichever of comma/tab/semicolon appears most in first line
    const first = allLines[0];
    const sepCandidates = [",", "\t", ";", " "];
    const sep = sepCandidates.reduce((best, s) =>
      (first.split(s).length > first.split(best).length ? s : best), ",");
    const splitLine = l => l.split(sep).map(s => s.trim());

    const firstParts = splitLine(first).filter(Boolean);
    const hasHeader = firstParts.some(p => isNaN(Number(p)) || p === "");
    const dataLines = hasHeader ? allLines.slice(1) : allLines;

    // -- Column detection --
    const TIME_KWS   = ["timestamp", "time", "t_s", "t_ms", "t_us", "time_s", "time_ms", "time_us", "ts", "stamp", "sample_time", "s"];
    const SIGNAL_KWS = ["emg", "ecg", "eeg", "eog", "adc", "val", "value", "signal", "voltage", "amplitude", "data", "ch0", "ch1", "ch2", "ch3", "ch4", "ch5", "ch6", "ch7", "raw", "sensor", "channel", "exg"];
    const LABEL_KWS  = ["label", "class", "target", "annotation", "gaze", "direction", "dir", "marker", "event", "category"];
    const SKIP_KWS   = ["flag", "id", "index", "tag"];

    let tsCol = -1, labelCol = -1;
    let valCols = [];  // v4: array of { colIdx, name }
    let detectedNames = {};

    if (hasHeader) {
      const hdr = firstParts.map(p => p.toLowerCase().trim());

      // Find timestamp column
      for (const kw of TIME_KWS) {
        const i = hdr.findIndex(h => h === kw || h.startsWith(kw) || h.endsWith(kw) || h.includes(kw));
        if (i >= 0) { tsCol = i; break; }
      }

      // Find label column
      for (const kw of LABEL_KWS) {
        const i = hdr.findIndex(h => h === kw || h.startsWith(kw) || h.includes(kw));
        if (i >= 0 && i !== tsCol) { labelCol = i; break; }
      }

      // Build skip set
      const skipSet = new Set(hdr.map((h, i) => {
        if (i === tsCol || i === labelCol) return i;
        if (SKIP_KWS.some(k => h.includes(k))) return i;
        return -1;
      }).filter(i => i >= 0));

      // v4: Find ALL signal columns (not just the first)
      for (let c = 0; c < hdr.length; c++) {
        if (skipSet.has(c)) continue;
        const h = hdr[c];
        const isSignal = SIGNAL_KWS.some(kw => h === kw || h.startsWith(kw) || h.includes(kw));
        if (isSignal) {
          valCols.push({ colIdx: c, name: firstParts[c] });
        }
      }

      // Fallback: if no signal columns found by keyword, pick numeric columns
      if (valCols.length === 0) {
        const nCheck = Math.min(50, dataLines.length);
        const nCols = firstParts.length;
        for (let c = 0; c < nCols; c++) {
          if (skipSet.has(c)) continue;
          const samples = [];
          for (let r = 0; r < nCheck; r++) {
            const parts = splitLine(dataLines[r]).filter(() => true);
            const v = parseFloat(parts[c]);
            if (!isNaN(v)) samples.push(v);
          }
          if (samples.length < 2) continue;
          const mean = samples.reduce((a, b) => a + b, 0) / samples.length;
          const variance = samples.reduce((a, v) => a + (v - mean) ** 2, 0) / samples.length;
          if (variance > 0.0001) {
            valCols.push({ colIdx: c, name: firstParts[c] || "col" + c });
          }
        }
      }

      // Ultimate fallback: first non-time column
      if (valCols.length === 0) {
        const fallback = tsCol === 0 ? 1 : 0;
        if (fallback < firstParts.length) {
          valCols.push({ colIdx: fallback, name: firstParts[fallback] || "col" + fallback });
        }
      }

      if (tsCol === -1) tsCol = 0;

      detectedNames = {
        ts: firstParts[tsCol] || "col" + tsCol,
        val: valCols.length > 0 ? valCols[0].name : "?",
        label: labelCol >= 0 ? (firstParts[labelCol] || "col" + labelCol) : null,
        channels: valCols.map(v => v.name),
      };
    } else {
      // No header: single column = signal; two columns = time,signal; more = time, signals...
      const nCols = firstParts.length;
      if (nCols === 1) {
        tsCol = -1;
        valCols = [{ colIdx: 0, name: "ch1" }];
      } else {
        tsCol = 0;
        for (let c = 1; c < nCols; c++) {
          valCols.push({ colIdx: c, name: "ch" + c });
        }
      }
      detectedNames = {
        ts: "col" + tsCol,
        val: valCols.length > 0 ? valCols[0].name : "col1",
        label: null,
        channels: valCols.map(v => v.name),
      };
    }

    // -- Parse rows --
    // v4: build channels map { name → values[] }
    const channelValues = {};
    for (const vc of valCols) channelValues[vc.name] = [];
    const timestamps = [];
    const labelRaw = [];

    for (const line of dataLines) {
      if (!line.trim()) continue;
      const parts = splitLine(line);

      // Check at least the first signal column is valid
      const firstVal = valCols.length > 0 && parts.length > valCols[0].colIdx
        ? parseFloat(parts[valCols[0].colIdx]) : NaN;
      if (isNaN(firstVal)) continue;

      // Parse all channels
      for (const vc of valCols) {
        const v = parts.length > vc.colIdx ? parseFloat(parts[vc.colIdx]) : 0;
        channelValues[vc.name].push(isNaN(v) ? 0 : v);
      }

      const ts = tsCol >= 0 && parts.length > tsCol ? parseFloat(parts[tsCol]) : NaN;
      if (!isNaN(ts)) timestamps.push(ts);

      // Always collect label (raw string) even if numeric
      if (labelCol >= 0 && parts.length > labelCol) {
        labelRaw.push(parts[labelCol].toLowerCase().trim());
      }
    }

    const firstChName = valCols.length > 0 ? valCols[0].name : null;
    const firstChValues = firstChName ? channelValues[firstChName] : [];
    if (firstChValues.length === 0) throw new Error("No numeric signal data found. Check your CSV format.");

    // Normalise timestamps to start from 0
    let tsArr = null;
    if (timestamps.length === firstChValues.length && timestamps.length > 2) {
      const t0 = timestamps[0];
      tsArr = new Float64Array(timestamps.map(t => t - t0));
    }

    // Convert raw labels → numeric: +1=right, 0=center, -1=left
    let labelArr = null;
    if (labelRaw.length === firstChValues.length && labelRaw.length > 0) {
      labelArr = new Float64Array(labelRaw.length);
      for (let i = 0; i < labelRaw.length; i++) {
        const lv = labelRaw[i];
        if (lv === 'right' || lv === 'r' || lv === '1') labelArr[i] = 1;
        else if (lv === 'left' || lv === 'l' || lv === '-1') labelArr[i] = -1;
        else labelArr[i] = 0;
      }
    }

    // v4: Build channels object { name: Float64Array }
    const channels = {};
    for (const vc of valCols) {
      channels[vc.name] = new Float64Array(channelValues[vc.name]);
    }

    return {
      // v4 multichannel
      channels,                              // { name: Float64Array }
      channelNames: valCols.map(v => v.name), // ordered list of channel names
      // v3 backward compat
      raw: channels[firstChName] || new Float64Array(0),
      timestamps: tsArr,
      labels: labelArr,
      labelNames: labelRaw.length === firstChValues.length ? labelRaw : null,
      hasHeader,
      headerCols: hasHeader ? firstParts.map(p => p.toLowerCase()) : null,
      detectedNames,
      tsCol,
      valCol: valCols.length > 0 ? valCols[0].colIdx : -1,
      valCols,
      labelCol,
    };
  }

  function estimateFs(timestamps, defaultFs = 2000) {
    if (!timestamps || timestamps.length < 3) return { fs: defaultFs, autoDetected: false, note: "No timestamps" };
    const diffs = [];
    const maxDiffs = Math.min(timestamps.length - 1, 5000);
    for (let i = 1; i <= maxDiffs; i++) {
      const dt = timestamps[i] - timestamps[i - 1];
      if (dt > 0) diffs.push(dt);
    }
    if (diffs.length === 0) return { fs: defaultFs, autoDetected: false, note: "Non-increasing timestamps" };
    diffs.sort((a, b) => a - b);
    const medDt = diffs[Math.floor(diffs.length / 2)];
    const candidates = [
      { unit: "s", fsRaw: 1 / medDt },
      { unit: "ms", fsRaw: 1 / (medDt * 1e-3) },
      { unit: "μs", fsRaw: 1 / (medDt * 1e-6) },
    ].filter(c => c.fsRaw >= 10 && c.fsRaw <= 500000)
      .map(c => ({ ...c, ...snapToStandardRate(c.fsRaw) }))
      .sort((a, b) => a.relErr - b.relErr);
    if (!candidates.length) return { fs: defaultFs, autoDetected: false, note: "Out of range" };
    const best = candidates[0];
    const usedFs = best.relErr < 0.10 ? best.snapped : Math.round(best.fsRaw);
    return { fs: Math.max(10, Math.min(500000, usedFs)), autoDetected: true, medDt, unit: best.unit, snapped: best.snapped, relErr: best.relErr };
  }

  // ═══════════════════════════════════════════════════════════════
  //  PIPELINE  (single channel)
  // ═══════════════════════════════════════════════════════════════
  function runPipeline(raw, fs, config) {
    const stages = {};
    const order = [];
    stages.raw = raw;
    order.push("raw");
    let current = new Float64Array(raw);

    if (config?.ma?.enabled) {
      current = movingAverage(current, Math.max(1, config.ma.window | 0));
      stages.ma = new Float64Array(current); order.push("ma");
    }
    if (config?.hp?.enabled) {
      const fc = +config.hp.fc, ord = Math.max(1, config.hp.order | 0);
      if (fc > 0 && fc < fs / 2) {
        const sects = butterworthHP(fc, fs, ord);
        current = config.hp.zeroPhase ? applyBiquadZeroPhase(current, sects) : applyBiquadCascade(current, sects);
        stages.hp = new Float64Array(current); order.push("hp");
      }
    }
    if (config?.lp?.enabled) {
      const fc = +config.lp.fc, ord = Math.max(1, config.lp.order | 0);
      if (fc > 0 && fc < fs / 2) {
        const sects = butterworthLP(fc, fs, ord);
        current = config.lp.zeroPhase ? applyBiquadZeroPhase(current, sects) : applyBiquadCascade(current, sects);
        stages.lp = new Float64Array(current); order.push("lp");
      }
    }
    if (Array.isArray(config?.notches)) {
      for (const n of config.notches) {
        if (!n.enabled) continue;
        const f0 = +n.f0, Q = +n.Q, passes = Math.max(1, n.passes | 0);
        if (f0 > 0 && f0 < fs / 2) {
          current = NotchFilter.apply(current, f0, fs, Q, passes);
          const key = `notch_${n.id ?? f0}`;
          stages[key] = new Float64Array(current); order.push(key);
        }
      }
    }
    if (config?.baseline?.enabled) {
      current = detrend(current, config.baseline.mode || "mean");
      stages.bl = new Float64Array(current); order.push("bl");
    }

    stages.final = new Float64Array(current);
    order.push("final");

    const snr = calcSNR(raw, stages.final);
    const statsRaw = calcStats(raw);
    const statsFinal = calcStats(stages.final);

    return { stages, order, metrics: { snr, statsRaw, statsFinal } };
  }

  // ═══════════════════════════════════════════════════════════════
  //  PIPELINE MULTI  (v4: run pipeline on all channels)
  // ═══════════════════════════════════════════════════════════════
  function runPipelineMulti(channels, fs, config) {
    const results = {};
    for (const [name, raw] of Object.entries(channels)) {
      results[name] = runPipeline(raw, fs, config);
    }
    return results;
  }

  // ═══════════════════════════════════════════════════════════════
  //  CROSS-CHANNEL ANALYSIS  (v4)
  // ═══════════════════════════════════════════════════════════════
  function differentialSignal(chA, chB) {
    const n = Math.min(chA.length, chB.length);
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = chA[i] - chB[i];
    return out;
  }

  function crossCorrelation(chA, chB, maxLag) {
    const n = Math.min(chA.length, chB.length);
    maxLag = maxLag || Math.min(n - 1, 1000);
    const result = new Float64Array(2 * maxLag + 1);
    // Normalise
    let sumA = 0, sumB = 0;
    for (let i = 0; i < n; i++) { sumA += chA[i]; sumB += chB[i]; }
    const meanA = sumA / n, meanB = sumB / n;
    let stdA = 0, stdB = 0;
    for (let i = 0; i < n; i++) {
      stdA += (chA[i] - meanA) ** 2;
      stdB += (chB[i] - meanB) ** 2;
    }
    stdA = Math.sqrt(stdA / n);
    stdB = Math.sqrt(stdB / n);
    const norm = n * stdA * stdB;
    if (norm < 1e-12) return result;

    for (let lag = -maxLag; lag <= maxLag; lag++) {
      let sum = 0;
      const start = Math.max(0, lag);
      const end = Math.min(n, n + lag);
      for (let i = start; i < end; i++) {
        sum += (chA[i] - meanA) * (chB[i - lag] - meanB);
      }
      result[lag + maxLag] = sum / norm;
    }
    return result;
  }

  // ═══════════════════════════════════════════════════════════════
  //  EOG GAZE DETECTION  (horizontal EOG — Left / Center / Right)
  // ═══════════════════════════════════════════════════════════════

  /** Return an empty EOG result (used for short signals). */
  function _eogEmpty(n) {
    return {
      crests: [], troughs: [], gazeEvents: [],
      gazeTimeline: new Float64Array(n),
      filtered: new Float64Array(n),
      thresholds: { pos: 0, neg: 0, mean: 0, std: 0 },
      stats: { left: 0, center: n, right: 0, totalEvents: 0, leftEvents: 0, rightEvents: 0 }
    };
  }

  function detectEOGGaze(signal, fs, cfg) {
    cfg = cfg || {};
    const thresholdK   = isFinite(cfg.thresholdK)  ? cfg.thresholdK  : 1.0;
    const refractoryMs = isFinite(cfg.refractoryMs) ? cfg.refractoryMs : 200;
    const n = signal.length;
    if (n < 10) return _eogEmpty(n);

    // 1. Band-pass: HP 0.1 Hz then LP 10 Hz (zero-phase)
    const hpCutoff = Math.min(0.1, fs / 2 - 0.01);
    const lpCutoff = Math.min(10,  fs / 2 - 0.01);
    let filtered = new Float64Array(signal);
    if (hpCutoff > 0 && hpCutoff < fs / 2) {
      filtered = applyBiquadZeroPhase(filtered, butterworthHP(hpCutoff, fs, 2));
    }
    if (lpCutoff > 0 && lpCutoff < fs / 2) {
      filtered = applyBiquadZeroPhase(filtered, butterworthLP(lpCutoff, fs, 2));
    }

    // 2. Adaptive threshold
    let sum = 0, sum2 = 0;
    for (let i = 0; i < n; i++) { sum += filtered[i]; sum2 += filtered[i] * filtered[i]; }
    const mean = sum / n;
    const std  = Math.sqrt(Math.max(0, sum2 / n - mean * mean));
    const posThresh =  mean + thresholdK * std;
    const negThresh =  mean - thresholdK * std;

    // 3 & 4. Peak detection (crests and troughs)
    const refSamples = Math.max(1, Math.round(refractoryMs / 1000 * fs));
    const crests  = [];
    const troughs = [];
    let lastCrest  = -refSamples;
    let lastTrough = -refSamples;

    for (let i = 1; i < n - 1; i++) {
      const v  = filtered[i];
      const vp = filtered[i - 1];
      const vn = filtered[i + 1];

      if (v > posThresh && v >= vp && v >= vn && (i - lastCrest) >= refSamples) {
        const hw = Math.round(0.025 * fs);
        const lo = Math.max(0, i - hw), hi = Math.min(n - 1, i + hw);
        let mxIdx = i;
        for (let j = lo; j <= hi; j++) if (filtered[j] > filtered[mxIdx]) mxIdx = j;
        crests.push(mxIdx);
        lastCrest = mxIdx;
      }

      if (v < negThresh && v <= vp && v <= vn && (i - lastTrough) >= refSamples) {
        const hw = Math.round(0.025 * fs);
        const lo = Math.max(0, i - hw), hi = Math.min(n - 1, i + hw);
        let mnIdx = i;
        for (let j = lo; j <= hi; j++) if (filtered[j] < filtered[mnIdx]) mnIdx = j;
        troughs.push(mnIdx);
        lastTrough = mnIdx;
      }
    }

    // 5. Build sorted gaze-event list
    const gazeEvents = [];
    crests.forEach(idx =>
      gazeEvents.push({ idx, direction: 'right', amplitude:  filtered[idx] - mean }));
    troughs.forEach(idx =>
      gazeEvents.push({ idx, direction: 'left',  amplitude: -(filtered[idx] - mean) }));
    gazeEvents.sort((a, b) => a.idx - b.idx);

    // 6. Per-sample gaze timeline
    const gazeTimeline = new Float64Array(n);
    const holdSamples  = Math.round(refSamples * 0.8);

    for (const ev of gazeEvents) {
      const val  = ev.direction === 'right' ? 1 : -1;
      const from = Math.max(0, ev.idx - Math.round(holdSamples * 0.3));
      const to   = Math.min(n - 1, ev.idx + holdSamples);
      for (let j = from; j <= to; j++) {
        if (gazeTimeline[j] === 0 || gazeTimeline[j] === val) gazeTimeline[j] = val;
      }
    }

    // 7. Count events
    let left = 0, right = 0, center = 0;
    for (let i = 0; i < n; i++) {
      if      (gazeTimeline[i] >  0.5) right++;
      else if (gazeTimeline[i] < -0.5) left++;
      else                              center++;
    }
    const totalEvents = gazeEvents.length;

    return {
      crests,
      troughs,
      gazeEvents,
      gazeTimeline,
      filtered,
      thresholds: { pos: posThresh, neg: negThresh, mean, std },
      stats: { left, center, right, totalEvents,
               leftEvents: troughs.length, rightEvents: crests.length }
    };
  }

  // ═══════════════════════════════════════════════════════════════
  //  EXPORT
  // ═══════════════════════════════════════════════════════════════
  global.NeuroLabEngine = {
    // Core
    parseSignal, estimateFs, runPipeline,
    // v4: Multichannel
    runPipelineMulti, differentialSignal, crossCorrelation,
    // Spectrum
    computeSpectrum, welchPSD, computeSpectrogram,
    // Analysis
    bandPower, rmsEnvelope, detectRPeaks, lttbDownsample,
    // EOG
    detectEOGGaze,
    // Metrics
    calcStats, calcSNR, signalQuality,
    // Audio
    encodeWav,
    // Constants
    EEG_BANDS,
  };
})(window);