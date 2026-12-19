"""Body language: fidgeting, self-touch (hand to face), posture shifts, shoulder shrugs."""
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from .models import pose_model

NOSE, MOUTH_L, MOUTH_R = 0, 9, 10
SH_L, SH_R, EL_L, EL_R, WR_L, WR_R = 11, 12, 13, 14, 15, 16
HAND_PTS = (15, 16, 17, 18, 19, 20)
MOVE_PTS = (11, 12, 13, 14, 15, 16)
DRAW_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


class BodyAnalyzer:
    def __init__(self):
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=pose_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self.lm = vision.PoseLandmarker.create_from_options(opts)
        self.prev = None
        self.prev_t = None

    def close(self):
        self.lm.close()

    def process(self, rgb, t):
        h, w = rgb.shape[:2]
        res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
        if not res.pose_landmarks:
            self.prev = None
            return None, None
        lms = res.pose_landmarks[0]
        pts = np.array([(p.x * w, p.y * h) for p in lms], dtype=np.float32)
        vis = np.array([getattr(p, "visibility", 1.0) or 0.0 for p in lms])
        if vis[SH_L] < 0.5 or vis[SH_R] < 0.5:
            self.prev = None
            return None, pts
        scale = float(np.linalg.norm(pts[SH_L] - pts[SH_R])) + 1e-6
        m = {}

        # Fidget: mean speed of shoulders/arms, in shoulder-widths per second
        cur = pts[list(MOVE_PTS)]
        if self.prev is not None and self.prev_t is not None:
            dt = max(1e-3, t - self.prev_t)
            mask = vis[list(MOVE_PTS)] > 0.5
            d = np.linalg.norm(cur - self.prev, axis=1) / scale / dt
            m["fidget"] = float(d[mask].mean()) if mask.any() else 0.0
        else:
            m["fidget"] = 0.0
        self.prev, self.prev_t = cur, t

        # Self-touch: any visible hand point close to nose / mouth
        face = pts[[NOSE, MOUTH_L, MOUTH_R]]
        touch = 0
        for i in HAND_PTS:
            if vis[i] > 0.5 and np.min(np.linalg.norm(face - pts[i], axis=1)) < 0.45 * scale:
                touch = 1
                break
        m["self_touch"] = touch

        # Shoulder height relative to nose (shrug / tension), normalised
        m["shoulder_raise"] = float((pts[NOSE, 1] - (pts[SH_L, 1] + pts[SH_R, 1]) / 2) / scale)
        m["lean"] = float(((pts[SH_L, 0] + pts[SH_R, 0]) / 2 - pts[NOSE, 0]) / scale)
        return m, pts
