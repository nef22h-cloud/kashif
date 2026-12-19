"""Windowed feature aggregation, personal baseline and the Behavioral Deviation Index.

The index answers ONE question: how far is this person's behaviour right now from
their own calm baseline? It does NOT say whether a statement is true."""
from collections import deque
import numpy as np

# name: (weight, direction, min_std, label_en, label_ar)
# direction +1: only an increase counts; 0: any change (up or down) counts.
FEATURES = {
    "blink_rate":      (1.0, 0, 4.0,  "Blink rate /min",     "معدل الرمش"),
    "gaze_away":       (1.0, 1, 0.08, "Gaze aversion",       "تجنب النظر"),
    "head_motion":     (0.8, 0, 4.0,  "Head motion",         "حركة الرأس"),
    "lip_press":       (1.0, 1, 0.05, "Lip press",           "ضغط الشفتين"),
    "brow_tension":    (0.7, 1, 0.05, "Brow tension",        "توتر الحاجبين"),
    "face_energy":     (0.6, 0, 0.15, "Facial activity",     "نشاط الوجه"),
    "micro_rate":      (1.0, 1, 1.5,  "Micro-expressions",   "التعابير الدقيقة"),
    "smile_asym":      (0.5, 1, 0.04, "Smile asymmetry",     "عدم تماثل الابتسامة"),
    "masked_smile":    (0.5, 1, 0.08, "Masked smile",        "ابتسامة مصطنعة"),
    "self_touch":      (0.8, 1, 0.08, "Hand-to-face",        "لمس الوجه"),
    "fidget":          (0.8, 0, 0.08, "Fidgeting",           "التململ"),
    "shoulder_raise":  (0.4, 0, 0.05, "Shoulder tension",    "رفع الكتفين"),
    "heart_rate":      (1.0, 1, 4.0,  "Heart rate (rPPG)",   "نبض القلب"),
    "pitch":           (0.8, 1, 8.0,  "Voice pitch",         "طبقة الصوت"),
    "pitch_var":       (0.4, 0, 0.03, "Pitch variability",   "تذبذب الصوت"),
    "pause_ratio":     (0.5, 0, 0.1,  "Pauses",              "التوقفات"),
    "response_latency": (0.8, 1, 0.4, "Response delay",      "تأخر الإجابة"),
}
CAP = 4.0


class Aggregator:
    """Keeps a rolling history of per-frame metrics and turns it into per-feature values."""

    def __init__(self):
        self.face = deque()
        self.body = deque()
        self.blinks = deque()
        self.micro = deque()

    def _trim(self, t):
        for q, span in ((self.face, 6), (self.body, 6), (self.blinks, 30), (self.micro, 30)):
            while q and t - q[0][0] > span:
                q.popleft()

    def add_face(self, t, m):
        self.face.append((t, m))
        if m.get("blink"):
            self.blinks.append((t, 1))
        for ev in m.get("micro_events", []):
            self.micro.append((t, ev))
        self._trim(t)

    def add_body(self, t, m):
        self.body.append((t, m))
        self._trim(t)

    def recent_micro(self, t, span=3.0):
        return [ev for tt, ev in self.micro if t - tt <= span]

    def features(self, t, hr=None, hr_q=0.0, voice=None, started=None):
        f = {}
        span_b = min(30.0, t - started) if started is not None else 30.0
        if span_b >= 8:
            f["blink_rate"] = len(self.blinks) * 60.0 / span_b
            f["micro_rate"] = len(self.micro) * 60.0 / span_b
        win = lambda q, s: [m for tt, m in q if t - tt <= s]
        fw = win(self.face, 3.0)
        if len(fw) >= 5:
            mean = lambda k: float(np.mean([m[k] for m in fw]))
            f["gaze_away"] = mean("gaze_away")
            f["head_motion"] = mean("head_speed")
            f["lip_press"] = mean("lip_press")
            f["brow_tension"] = float(np.mean([max(m["brow_furrow"], m["brow_raise"]) for m in fw]))
            f["face_energy"] = mean("face_energy")
            f["smile_asym"] = mean("smile_asym")
            f["masked_smile"] = mean("masked_smile")
        bw = win(self.body, 3.0)
        if len(bw) >= 5:
            f["self_touch"] = float(np.mean([m["self_touch"] for m in bw]))
            f["fidget"] = float(np.mean([m["fidget"] for m in bw]))
            f["shoulder_raise"] = float(np.mean([m["shoulder_raise"] for m in bw]))
        if hr is not None and hr_q >= 0.25:
            f["heart_rate"] = hr
        for k, v in (voice or {}).items():
            if k in FEATURES:
                f[k] = v
        return f


class Baseline:
    def __init__(self):
        self.samples = []
        self.mean, self.std = {}, {}
        self.ready = False

    def add(self, f):
        self.samples.append(f)

    def finalize(self):
        for k, (_, _, min_std, *_r) in FEATURES.items():
            vals = [s[k] for s in self.samples if k in s]
            if len(vals) >= 5:
                self.mean[k] = float(np.mean(vals))
                self.std[k] = max(float(np.std(vals)), min_std)
        self.ready = bool(self.mean)
        return self.ready


class Scorer:
    def __init__(self, baseline, smooth=0.15):
        self.b = baseline
        self.alpha = smooth
        self.index = 0.0

    def score(self, f):
        contrib = {}
        wsum = 0.0
        total = 0.0
        for k, v in f.items():
            if k not in self.b.mean:
                continue
            w, direction, *_r = FEATURES[k]
            z = (v - self.b.mean[k]) / self.b.std[k]
            c = max(0.0, z) if direction == 1 else abs(z)
            c = min(CAP, c)
            # Small deviations (|z| < 1) are normal noise: count only the excess.
            c = max(0.0, c - 1.0) / (CAP - 1.0)
            contrib[k] = (z, c)
            total += w * c
            wsum += w
        raw = 100.0 * total / wsum if wsum else 0.0
        self.index += self.alpha * (raw - self.index)
        drivers = sorted(((w_c[1] * FEATURES[k][0], k) for k, w_c in contrib.items()), reverse=True)
        return self.index, raw, contrib, [k for s, k in drivers[:3] if s > 0.05]


def level(index):
    if index < 25:
        return "BASELINE", "ضمن السلوك الطبيعي", (80, 200, 80)
    if index < 50:
        return "ELEVATED", "انحراف متوسط", (0, 190, 255)
    return "HIGH", "انحراف مرتفع", (40, 40, 230)
