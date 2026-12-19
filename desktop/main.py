#!/usr/bin/env python3
"""KASHIF - multimodal behavioral analysis for interviews.

Live webcam:   python main.py
Video file:    python main.py --source interview.mp4
No window:     python main.py --source interview.mp4 --headless --segment-every 20
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from kashif.face import FaceAnalyzer
from kashif.rppg import HeartRateEstimator
from kashif.scoring import Aggregator, Baseline, Scorer
from kashif import hud, report


def parse_args():
    ap = argparse.ArgumentParser(description="Behavioral deviation analysis (face, eyes, body, heart rate, voice)")
    ap.add_argument("--source", default="0", help="camera index (0) or path to a video file")
    ap.add_argument("--baseline", type=float, default=45, help="seconds of calm baseline at the start")
    ap.add_argument("--questions", help="text file, one question per line (shown in the console on N)")
    ap.add_argument("--segment-every", type=float, default=0, help="auto-start a new segment every N seconds")
    ap.add_argument("--no-body", action="store_true", help="disable body/pose analysis")
    ap.add_argument("--no-voice", action="store_true", help="disable microphone analysis")
    ap.add_argument("--no-hr", action="store_true", help="disable heart-rate (rPPG)")
    ap.add_argument("--no-mirror", action="store_true", help="do not mirror the webcam view")
    ap.add_argument("--headless", action="store_true", help="no window (for video files)")
    ap.add_argument("--max-width", type=int, default=960, help="resize frames wider than this")
    ap.add_argument("--out", default="reports", help="output folder")
    return ap.parse_args()


class Session:
    def __init__(self, a):
        self.a = a
        self.is_cam = a.source.isdigit()
        self.cap = cv2.VideoCapture(int(a.source) if self.is_cam else a.source)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open source: {a.source}")
        if self.is_cam:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0

        self.face = FaceAnalyzer()
        self.body = None
        if not a.no_body:
            from kashif.body import BodyAnalyzer
            self.body = BodyAnalyzer()
        self.hr = None if a.no_hr else HeartRateEstimator(fs=min(30.0, self.fps))
        self.voice = None
        if self.is_cam and not a.no_voice:
            from kashif.voice import VoiceAnalyzer
            self.voice = VoiceAnalyzer()
            self.voice.start()

        self.questions = []
        if a.questions:
            self.questions = [l.strip() for l in Path(a.questions).read_text(encoding="utf-8").splitlines() if l.strip()]

        self.agg = Aggregator()
        self.baseline = Baseline()
        self.scorer = None
        self.calib_start = 0.0
        self.baseline_end = a.baseline
        self.samples, self.segments, self.history = [], [], []
        self.segment = None
        self.last_sample = -1.0
        self.last_ms = -1
        self.state = dict(calibrating=True, calib_progress=0.0, index=0.0, history=self.history,
                          features={}, contrib={}, face=False, hr=None, hr_q=0.0)
        self.stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.out = Path(a.out) / self.stamp

    # ---- controls -------------------------------------------------------
    def next_segment(self, t):
        if self.state["calibrating"]:
            print("[session] finish the baseline before starting questions")
            return
        self._close_segment()
        n = len(self.segments) + 1
        q = self.questions[n - 1] if n - 1 < len(self.questions) else ""
        self.segment = f"Q{n}"
        self.segments.append(dict(label=self.segment, question=q, start=t, latency=None))
        if self.voice:
            self.voice.mark_question()
        print(f"\n>>> {self.segment}: {q}" if q else f"\n>>> {self.segment}")

    def _close_segment(self):
        if self.segments and self.voice:
            self.segments[-1]["latency"] = self.voice.latency

    def recalibrate(self, t):
        self.baseline = Baseline()
        self.scorer = None
        self.calib_start = t
        self.state["calibrating"] = True
        if self.hr:
            self.hr.reset()
        print("[session] recalibrating baseline")

    # ---- main loop ------------------------------------------------------
    def run(self):
        t0 = time.monotonic()
        frame_i = 0
        win = "KASHIF"
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            t = (time.monotonic() - t0) if self.is_cam else frame_i / self.fps
            frame_i += 1
            if frame.shape[1] > self.a.max_width:
                s = self.a.max_width / frame.shape[1]
                frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            ms = max(int(t * 1000), self.last_ms + 1)
            self.last_ms = ms
            tt = ms / 1000.0

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            fm, fpts, rois = self.face.process(rgb, tt)
            bm = bpts = None
            if self.body:
                bm, bpts = self.body.process(rgb, tt)
            if fm:
                self.agg.add_face(tt, fm)
                if self.hr:
                    self.hr.add(frame, rois, tt)
            if bm:
                self.agg.add_body(tt, bm)
            self.state.update(face=fm is not None, fm=fm, micro_recent=self.agg.recent_micro(tt))
            if self.hr:
                self.state.update(hr=self.hr.bpm, hr_q=self.hr.quality)

            if self.a.segment_every and not self.state["calibrating"]:
                due = self.baseline_end + self.a.segment_every * len(self.segments)
                if tt >= due:
                    self.next_segment(tt)

            if tt - self.last_sample >= 0.5:
                self.last_sample = tt
                self._sample(tt)

            if not self.a.headless:
                view = hud.draw_overlays(frame, fpts, rois, bpts, fm, None)
                if self.is_cam and not self.a.no_mirror:
                    view = cv2.flip(view, 1)
                panel = hud.draw_panel(view.shape[0], self.state)
                canvas = np.hstack([view, panel])
                cv2.imshow(win, canvas)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("n"):
                    self.next_segment(tt)
                elif k == ord("b"):
                    self.recalibrate(tt)
                elif k == ord("s"):
                    self.out.mkdir(parents=True, exist_ok=True)
                    p = self.out / f"shot_{tt:.1f}.png"
                    cv2.imwrite(str(p), canvas)
                    print(f"[session] saved {p}")
            elif frame_i % 300 == 0:
                print(f"  t={tt:6.1f}s  index={self.state['index']:5.1f}  face={'yes' if fm else 'no'}")

        self._close_segment()
        self.finish(tt if frame_i else 0.0)

    def _sample(self, t):
        voice = self.voice.metrics() if self.voice else None
        f = self.agg.features(t, self.state["hr"], self.state["hr_q"], voice, started=self.calib_start)
        self.state["features"] = f
        if self.state["calibrating"]:
            if f:
                self.baseline.add(f)
            elapsed = t - self.calib_start
            self.state["calib_progress"] = min(1.0, elapsed / self.a.baseline)
            if elapsed >= self.a.baseline:
                if self.baseline.finalize():
                    self.scorer = Scorer(self.baseline)
                    self.state["calibrating"] = False
                    self.baseline_end = t
                    print(f"[session] baseline ready ({len(self.baseline.mean)} signals). Press N to start each question.")
                else:
                    print("[session] not enough data for a baseline yet (is the face visible?); extending")
                    self.calib_start = t - self.a.baseline * 0.5
            return
        idx, raw, contrib, drivers = self.scorer.score(f)
        self.state.update(index=idx, contrib=contrib)
        self.history.append((t, idx))
        if len(self.history) > 400:
            del self.history[:100]
        self.samples.append(dict(t=t, segment=self.segment, index=idx, raw=raw, features=f,
                                 contrib=contrib, drivers=drivers))

    def finish(self, t_end):
        self.cap.release()
        self.face.close()
        if self.body:
            self.body.close()
        if self.voice:
            self.voice.stop()
        if not self.a.headless:
            cv2.destroyAllWindows()
        meta = dict(source=self.a.source, started=self.stamp, duration=t_end, baseline_seconds=self.a.baseline)
        if not self.baseline.ready:
            print("[session] session ended before a baseline was built; no report.")
            return
        path = report.write(self.out, self.samples, self.segments, self.baseline, self.baseline_end, meta)
        print(f"\n[session] report: {path.resolve()}")
        for r in report.summarize(self.samples, self.segments):
            print(f"  {r['label']}: mean {r['mean']:5.1f}  peak {r['peak']:5.1f}  drivers: {', '.join(r['drivers']) or '-'}")


if __name__ == "__main__":
    Session(parse_args()).run()
