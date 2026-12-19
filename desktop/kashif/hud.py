"""On-screen display: overlays on the video plus a live analysis panel."""
import cv2
import numpy as np

from .face import DRAW_POINTS
from .body import DRAW_EDGES
from .scoring import FEATURES, level

PANEL_W = 380
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, DIM = (240, 240, 240), (150, 150, 150), (70, 70, 70)
ACCENT = (0, 140, 255)


def txt(img, s, x, y, scale=0.5, color=WHITE, thick=1):
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def draw_overlays(frame, face_pts, rois, body_pts, fm, micro_recent):
    if body_pts is not None:
        for a, b in DRAW_EDGES:
            cv2.line(frame, tuple(map(int, body_pts[a])), tuple(map(int, body_pts[b])), (200, 160, 60), 2, cv2.LINE_AA)
    if face_pts is not None:
        for i in DRAW_POINTS:
            cv2.circle(frame, tuple(map(int, face_pts[i])), 2, (80, 255, 180), -1, cv2.LINE_AA)
        for x1, y1, x2, y2 in rois:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 60, 255), 1)
        if fm:
            for iris in (468, 473):
                c = face_pts[iris]
                end = c + np.array([fm["gaze_h"], fm["gaze_v"]]) * 120
                cv2.arrowedLine(frame, tuple(map(int, c)), tuple(map(int, end)), (0, 220, 255), 2, tipLength=0.3)
    return frame


def draw_panel(h, st):
    p = np.full((h, PANEL_W, 3), 24, np.uint8)
    y = 30
    txt(p, "KASHIF  behavioral analysis", 14, y, 0.6, WHITE, 2)
    y += 28
    if st["calibrating"]:
        prog = st["calib_progress"]
        txt(p, f"CALIBRATING BASELINE  {int(prog * 100)}%", 14, y, 0.5, ACCENT, 1)
        cv2.rectangle(p, (14, y + 8), (PANEL_W - 14, y + 16), DIM, -1)
        cv2.rectangle(p, (14, y + 8), (14 + int((PANEL_W - 28) * prog), y + 16), ACCENT, -1)
        txt(p, "Ask neutral questions (name, city...)", 14, y + 38, 0.45, GREY)
        y += 60
    else:
        idx = st["index"]
        tag, _, col = level(idx)
        txt(p, f"{idx:4.0f}", 14, y + 44, 1.7, col, 3)
        txt(p, "deviation index", 140, y + 18, 0.45, GREY)
        txt(p, tag, 140, y + 44, 0.7, col, 2)
        y += 60
        cv2.rectangle(p, (14, y), (PANEL_W - 14, y + 8), DIM, -1)
        cv2.rectangle(p, (14, y), (14 + int((PANEL_W - 28) * min(idx, 100) / 100), y + 8), col, -1)
        y += 14
        # sparkline of the last 60 s
        hist = st["history"]
        gh = 50
        cv2.rectangle(p, (14, y), (PANEL_W - 14, y + gh), (40, 40, 40), -1)
        for th in (25, 50):
            yy = y + gh - int(gh * th / 100)
            cv2.line(p, (14, yy), (PANEL_W - 14, yy), DIM, 1)
        if len(hist) > 1:
            t_end = hist[-1][0]
            pts = [(14 + int((PANEL_W - 28) * (1 - (t_end - t) / 60)), y + gh - int(gh * min(v, 100) / 100))
                   for t, v in hist if t_end - t <= 60]
            if len(pts) > 1:
                cv2.polylines(p, [np.array(pts, np.int32)], False, ACCENT, 2, cv2.LINE_AA)
        y += gh + 8
    seg = st.get("segment")
    txt(p, f"Segment: {seg}" if seg else "Segment: -  (press N for a question)", 14, y + 10, 0.45, WHITE)
    y += 26

    # feature contributions
    contrib = st.get("contrib", {})
    feats = st.get("features", {})
    txt(p, "signal              value     z", 14, y + 8, 0.42, GREY)
    y += 18
    for k, meta in FEATURES.items():
        if k not in feats:
            continue
        v = feats[k]
        z, c = contrib.get(k, (0.0, 0.0))
        col = (80, 200, 80) if c < 0.15 else (0, 190, 255) if c < 0.45 else (40, 40, 230)
        bw = int(90 * min(1.0, c))
        cv2.rectangle(p, (PANEL_W - 104, y - 9), (PANEL_W - 104 + 90, y + 1), (45, 45, 45), -1)
        if bw:
            cv2.rectangle(p, (PANEL_W - 104, y - 9), (PANEL_W - 104 + bw, y + 1), col, -1)
        txt(p, meta[3][:18], 14, y, 0.4, WHITE)
        txt(p, f"{v:7.2f}", 160, y, 0.4, GREY)
        txt(p, f"{z:+.1f}" if not st["calibrating"] else "", 225, y, 0.4, col)
        y += 17
        if y > h - 120:
            break

    y = max(y + 8, h - 110)
    fm = st.get("fm") or {}
    hr = st.get("hr")
    txt(p, f"HR: {hr:.0f} bpm (q {st['hr_q']:.2f})" if hr else "HR: measuring...", 14, y, 0.45, WHITE)
    txt(p, f"Emotion: {fm.get('dominant_emotion', '-')}", 200, y, 0.45, WHITE)
    y += 20
    micro = st.get("micro_recent") or []
    txt(p, "Micro: " + (", ".join(f"{n} {d * 1000:.0f}ms" for n, d in micro[-2:]) or "-"), 14, y, 0.42, (0, 220, 255))
    y += 20
    if not st["face"]:
        txt(p, "NO FACE DETECTED", 14, y, 0.5, (40, 40, 230), 2)
    y += 22
    txt(p, "N next question  B recalibrate  S shot  Q quit", 14, h - 10, 0.4, GREY)
    return p
