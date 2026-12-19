"""Voice analysis from the microphone: pitch, pitch variability, loudness, pauses and
response latency (time from a question being marked to the first speech)."""
import threading
import time
from collections import deque
import numpy as np

try:
    import sounddevice as sd
except Exception:   # not installed or no PortAudio
    sd = None


class VoiceAnalyzer:
    def __init__(self, sr=16000, frame=0.04):
        self.sr, self.n = sr, int(sr * frame)
        self.frames = deque(maxlen=int(10 / frame))   # (t, rms, pitch or 0)
        self.lock = threading.Lock()
        self.noise = None
        self.stream = None
        self.enabled = False
        self.question_t = None
        self.latency = None
        self._pending = np.zeros(0, dtype=np.float32)

    def start(self):
        if sd is None:
            print("[voice] sounddevice not available: voice analysis disabled")
            return False
        try:
            self.stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="float32",
                                         blocksize=self.n, callback=self._cb)
            self.stream.start()
            self.enabled = True
        except Exception as e:
            print(f"[voice] microphone unavailable ({e}): voice analysis disabled")
        return self.enabled

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()

    def _pitch(self, x):
        x = x - x.mean()
        lo, hi = int(self.sr / 400), int(self.sr / 75)
        ac = np.correlate(x, x, mode="full")[len(x) - 1:]
        if ac[0] <= 0 or hi >= len(ac):
            return 0.0
        k = lo + int(np.argmax(ac[lo:hi]))
        return self.sr / k if ac[k] / ac[0] > 0.45 else 0.0

    def _cb(self, indata, frames, ti, status):
        x = indata[:, 0].copy()
        now = time.monotonic()
        rms = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
        if self.noise is None:
            self.noise = rms
        voiced = rms > max(self.noise * 3, 0.005)
        if not voiced:
            self.noise = 0.98 * self.noise + 0.02 * rms
        p = self._pitch(x) if voiced else 0.0
        with self.lock:
            self.frames.append((now, rms, p, voiced))
            if voiced and self.question_t is not None and self.latency is None:
                self.latency = now - self.question_t

    def mark_question(self):
        with self.lock:
            self.question_t = time.monotonic()
            self.latency = None

    def metrics(self, window=4.0):
        if not self.enabled:
            return {}
        now = time.monotonic()
        with self.lock:
            fr = [f for f in self.frames if now - f[0] <= window]
            lat = self.latency
        if not fr:
            return {}
        voiced = [f for f in fr if f[3]]
        pitches = [f[2] for f in voiced if f[2] > 0]
        m = {
            "voice_active": len(voiced) / len(fr),
            "pause_ratio": 1 - len(voiced) / len(fr),
        }
        if len(pitches) >= 5:
            m["pitch"] = float(np.median(pitches))
            m["pitch_var"] = float(np.std(pitches) / (np.mean(pitches) + 1e-6))
        if voiced:
            m["loudness"] = float(np.mean([f[1] for f in voiced]))
        if lat is not None:
            m["response_latency"] = lat
        return m
