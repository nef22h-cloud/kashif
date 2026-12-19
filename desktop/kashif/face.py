"""Face analysis: blinks, gaze, head pose, facial muscle activity (blendshapes),
emotion proxies and micro-expression detection, built on MediaPipe FaceLandmarker."""
import math
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from .models import face_model

# Landmark indices (MediaPipe face mesh, 478 points incl. iris)
R_EYE = dict(outer=33, inner=133, top=159, bottom=145, iris=468)
L_EYE = dict(outer=263, inner=362, top=386, bottom=374, iris=473)
FOREHEAD = (67, 297, 10, 151)       # x-left, x-right, y-top, y-bottom
R_CHEEK, L_CHEEK = 50, 280
DRAW_POINTS = [33, 133, 159, 145, 263, 362, 386, 374, 468, 473,
               61, 291, 0, 17, 13, 14, 70, 105, 107, 336, 334, 300, 1, 152]

# Emotion proxies from blendshape combinations (FACS-inspired).
EMOTIONS = {
    "happy":    [("mouthSmileLeft", .5), ("mouthSmileRight", .5), ("cheekSquintLeft", .25), ("cheekSquintRight", .25)],
    "surprise": [("eyeWideLeft", .3), ("eyeWideRight", .3), ("browOuterUpLeft", .25), ("browOuterUpRight", .25), ("jawOpen", .4)],
    "fear":     [("eyeWideLeft", .3), ("eyeWideRight", .3), ("browInnerUp", .5), ("mouthStretchLeft", .3), ("mouthStretchRight", .3)],
    "anger":    [("browDownLeft", .5), ("browDownRight", .5), ("eyeSquintLeft", .25), ("eyeSquintRight", .25), ("mouthPressLeft", .2), ("mouthPressRight", .2)],
    "disgust":  [("noseSneerLeft", .6), ("noseSneerRight", .6), ("mouthUpperUpLeft", .3), ("mouthUpperUpRight", .3)],
    "sadness":  [("mouthFrownLeft", .5), ("mouthFrownRight", .5), ("browInnerUp", .5)],
    "contempt": [],   # computed from smile asymmetry
}


class MicroExpressionDetector:
    """Flags short (<= 0.5 s) bursts of an emotion above its slow-moving level."""

    def __init__(self, rise=0.18, min_dur=0.04, max_dur=0.5, tau=2.0):
        self.rise, self.min_dur, self.max_dur, self.tau = rise, min_dur, max_dur, tau
        self.slow = {}
        self.onset = {}
        self.last_t = None

    def update(self, t, scores):
        events = []
        dt = 0.033 if self.last_t is None else max(1e-3, t - self.last_t)
        self.last_t = t
        a = 1 - math.exp(-dt / self.tau)
        for name, v in scores.items():
            s = self.slow.get(name, v)
            active = v - s > self.rise
            if active and name not in self.onset:
                self.onset[name] = t
            elif not active and name in self.onset:
                dur = t - self.onset.pop(name)
                if self.min_dur <= dur <= self.max_dur:
                    events.append((name, dur))
            # Do not let the baseline chase a burst while it is active.
            if not active:
                self.slow[name] = s + a * (v - s)
            else:
                self.slow.setdefault(name, s)
        return events


class FaceAnalyzer:
    def __init__(self):
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=face_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.lm = vision.FaceLandmarker.create_from_options(opts)
        self.micro = MicroExpressionDetector()
        self.blink_closed = False
        self.prev_pose = None
        self.prev_bs = None
        self.prev_t = None

    def close(self):
        self.lm.close()

    @staticmethod
    def _gaze(pts, eye):
        o, i, tp, bt, ir = (pts[eye[k]] for k in ("outer", "inner", "top", "bottom", "iris"))
        width = np.linalg.norm(i - o) + 1e-6
        axis = (i - o) / width
        h = float(np.dot(ir - o, axis) / width)                 # 0 = outer corner, 1 = inner
        height = np.linalg.norm(bt - tp) + 1e-6
        v = float(np.dot(ir - tp, (bt - tp) / height) / height)  # 0 = top lid, 1 = bottom lid
        return h, v

    @staticmethod
    def _euler(m):
        r = np.asarray(m)[:3, :3]
        pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
        yaw = math.degrees(math.asin(max(-1.0, min(1.0, -r[2, 0]))))
        roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
        return yaw, pitch, roll

    def process(self, rgb, t):
        """Returns (metrics dict or None, landmarks in pixels or None, rppg ROI list)."""
        h, w = rgb.shape[:2]
        res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
        if not res.face_landmarks:
            self.prev_pose = self.prev_bs = None
            return None, None, []

        pts = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float32)
        bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
        g = lambda k: bs.get(k, 0.0)
        m = {}

        # Blinks (hysteresis on blendshape eye closure)
        closure = (g("eyeBlinkLeft") + g("eyeBlinkRight")) / 2
        m["eye_closure"] = closure
        m["blink"] = 0
        if not self.blink_closed and closure > 0.55:
            self.blink_closed = True
            m["blink"] = 1
        elif self.blink_closed and closure < 0.35:
            self.blink_closed = False

        # Gaze (iris position inside the eye)
        rh, rv = self._gaze(pts, R_EYE)
        lh, lv = self._gaze(pts, L_EYE)
        m["gaze_h"] = (rh + lh) / 2 - 0.5
        m["gaze_v"] = (rv + lv) / 2 - 0.5

        # Head pose and motion
        yaw = pitch = roll = 0.0
        if res.facial_transformation_matrixes:
            yaw, pitch, roll = self._euler(res.facial_transformation_matrixes[0])
        m.update(yaw=yaw, pitch=pitch, roll=roll)
        dt = None if self.prev_t is None else max(1e-3, t - self.prev_t)
        if self.prev_pose is not None and dt:
            m["head_speed"] = float(np.linalg.norm(np.subtract((yaw, pitch, roll), self.prev_pose))) / dt
        else:
            m["head_speed"] = 0.0
        self.prev_pose = (yaw, pitch, roll)
        # Looking away = eyes off-centre or head turned
        m["gaze_away"] = int(abs(m["gaze_h"]) > 0.13 or abs(yaw) > 18 or pitch < -15 or m["gaze_v"] > 0.25)

        # Facial muscle cues
        m["lip_press"] = max((g("mouthPressLeft") + g("mouthPressRight")) / 2,
                             (g("mouthRollLower") + g("mouthRollUpper")) / 2)
        m["brow_raise"] = g("browInnerUp")
        m["brow_furrow"] = (g("browDownLeft") + g("browDownRight")) / 2
        smile = (g("mouthSmileLeft") + g("mouthSmileRight")) / 2
        m["smile"] = smile
        m["smile_asym"] = abs(g("mouthSmileLeft") - g("mouthSmileRight"))
        cheek = (g("cheekSquintLeft") + g("cheekSquintRight") + g("eyeSquintLeft") + g("eyeSquintRight")) / 4
        m["masked_smile"] = int(smile > 0.35 and cheek < 0.15)   # smile without eye involvement

        vec = np.array([c.score for c in res.face_blendshapes[0]])
        m["face_energy"] = 0.0 if self.prev_bs is None or not dt else float(np.abs(vec - self.prev_bs).mean() / dt)
        self.prev_bs = vec
        self.prev_t = t

        # Emotion proxies + micro-expressions
        emo = {k: min(1.0, sum(g(n) * wt for n, wt in v)) for k, v in EMOTIONS.items() if v}
        emo["contempt"] = min(1.0, m["smile_asym"] * 2)
        m["emotions"] = emo
        m["dominant_emotion"] = max(emo, key=emo.get) if max(emo.values()) > 0.25 else "neutral"
        m["micro_events"] = self.micro.update(t, emo)

        # rPPG regions (forehead + both cheeks), in pixels
        fx1, fx2 = pts[FOREHEAD[0], 0], pts[FOREHEAD[1], 0]
        fy1, fy2 = pts[FOREHEAD[2], 1], pts[FOREHEAD[3], 1]
        fy1 = fy1 + (fy2 - fy1) * 0.25
        r = max(4.0, np.linalg.norm(pts[R_EYE["outer"]] - pts[R_EYE["inner"]]) * 0.45)
        rois = [(fx1, fy1, fx2, fy2)]
        for c in (pts[R_CHEEK], pts[L_CHEEK]):
            rois.append((c[0] - r, c[1] - r, c[0] + r, c[1] + r))
        rois = [tuple(int(v) for v in b) for b in rois]
        return m, pts, rois
