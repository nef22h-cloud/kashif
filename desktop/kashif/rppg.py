"""Contactless heart rate from skin colour changes (remote photoplethysmography, POS method,
Wang et al. 2017). Needs steady lighting and a mostly still face; reports a quality score."""
from collections import deque
import numpy as np


class HeartRateEstimator:
    def __init__(self, window=12.0, fs=30.0, lo=0.75, hi=3.0):
        self.window, self.fs, self.lo, self.hi = window, fs, lo, hi
        self.buf = deque()
        self.bpm = None
        self.quality = 0.0
        self._last_calc = -1e9

    def add(self, frame_bgr, rois, t):
        vals = []
        h, w = frame_bgr.shape[:2]
        for x1, y1, x2, y2 in rois:
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            if x2 - x1 > 3 and y2 - y1 > 3:
                vals.append(frame_bgr[y1:y2, x1:x2].reshape(-1, 3).mean(axis=0))
        if not vals:
            return
        b, g, r = np.mean(vals, axis=0)
        self.buf.append((t, r, g, b))
        while self.buf and t - self.buf[0][0] > self.window:
            self.buf.popleft()
        if t - self._last_calc >= 1.0:
            self._last_calc = t
            self._estimate()

    def reset(self):
        self.buf.clear()
        self.bpm, self.quality = None, 0.0

    def _estimate(self):
        if len(self.buf) < 60:
            return
        arr = np.array(self.buf)
        t = arr[:, 0]
        if t[-1] - t[0] < 6.0:
            return
        tu = np.arange(t[0], t[-1], 1.0 / self.fs)
        rgb = np.stack([np.interp(tu, t, arr[:, k]) for k in (1, 2, 3)])  # 3 x N

        n = rgb.shape[1]
        l = int(1.6 * self.fs)
        H = np.zeros(n)
        P = np.array([[0, 1, -1], [-2, 1, 1]])
        for s in range(0, n - l + 1):
            c = rgb[:, s:s + l]
            mu = c.mean(axis=1, keepdims=True)
            if np.any(mu == 0):
                continue
            S = P @ (c / mu)
            sd1 = S[1].std()
            hh = S[0] + (S[0].std() / sd1 if sd1 > 0 else 0) * S[1]
            H[s:s + l] += hh - hh.mean()

        H = H - np.polyval(np.polyfit(np.arange(n), H, 2), np.arange(n))
        H *= np.hanning(n)
        nfft = 1 << int(np.ceil(np.log2(n * 4)))
        spec = np.abs(np.fft.rfft(H, nfft)) ** 2
        freqs = np.fft.rfftfreq(nfft, 1.0 / self.fs)
        band = (freqs >= self.lo) & (freqs <= self.hi)
        if not band.any() or spec[band].sum() == 0:
            return
        fb, sb = freqs[band], spec[band]
        k = int(np.argmax(sb))
        peak = fb[k]
        near = np.abs(fb - peak) < 0.1
        self.quality = float(sb[near].sum() / sb.sum())
        bpm = peak * 60
        self.bpm = bpm if self.bpm is None else 0.7 * self.bpm + 0.3 * bpm
