import shutil
import subprocess

import cv2
import numpy as np
import pytest

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")


def _make_video(path, with_audio=True):
    """9 s, 25 fps, 640x360: three solid-colour scenes with burned-in captions."""
    w, h, fps = 640, 360, 25
    raw = path.with_suffix(".raw.mp4")
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    scenes = [((200, 60, 20), "HELLO WORLD"), ((30, 160, 30), "SECOND CAPTION"), ((20, 40, 200), None)]
    for color, caption in scenes:
        for _ in range(3 * fps):
            frame = np.full((h, w, 3), color, np.uint8)
            if caption:
                cv2.putText(frame, caption, (40, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8, cv2.LINE_AA)
                cv2.putText(frame, caption, (40, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
            vw.write(frame)
    vw.release()
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(raw)]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=9", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    raw.unlink()
    return path


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory):
    d = tmp_path_factory.mktemp("vids")
    return _make_video(d / "synthetic.mp4")


@pytest.fixture(scope="session")
def silent_video(tmp_path_factory):
    d = tmp_path_factory.mktemp("vids2")
    return _make_video(d / "silent.mp4", with_audio=False)
