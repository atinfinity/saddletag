"""結果 JSON に書き込む実行環境の記録（ライブラリの版と実行日）。results/*.json の `env` に入れる。"""
import datetime
import platform
from importlib import metadata


def _ver(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def env_info():
    import cv2
    import numpy
    return {
        "date": datetime.date.today().isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": numpy.__version__,
        "opencv": cv2.__version__,
        "opencv_dist": _ver("opencv-python") or _ver("opencv-python-headless") or _ver("opencv-contrib-python"),
        "pupil_apriltags": _ver("pupil-apriltags"),
        "saddletag": _ver("saddletag"),
    }
