"""Download and cache the MediaPipe model files on first run."""
from pathlib import Path
import urllib.request

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/latest/face_landmarker.task")
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")


def ensure(name: str, url: str) -> str:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / name
    if not path.exists() or path.stat().st_size == 0:
        print(f"[models] Downloading {name} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return str(path)


def face_model() -> str:
    return ensure("face_landmarker.task", FACE_URL)


def pose_model() -> str:
    return ensure("pose_landmarker_lite.task", POSE_URL)
