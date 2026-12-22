"""Run o-eFMT on the paper's sequences and compare the trajectory error with Tables I and II.

The metric is the authors' (it gives their table values on their own Fig. 7 curves): the estimated path
is scaled by the ratio of path lengths and anchored at the first pose, with no rotation or translation fit.
"""
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "docker" / "reference"
BINARY = ROOT / "build" / "image_main"
CAMPUS = Path(os.environ.get("OEFMT_CAMPUS", "/data/campus"))
# sequence: (max, mean, median) of o-eFMT in metres, Tables II, II and I of the paper
PAPER = {
    "circle": (1.01, 0.58, 0.58),
    "analemma": (8.7, 5.2, 5.4),
    "campus": (27.3, 15.7, 18.8),
}


def path_length(xy):
    return np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()


def ate(estimate, truth):
    """Maximum, mean and median error after length scaling and anchoring the first pose."""
    scaled = (estimate - estimate[0]) * path_length(truth) / path_length(estimate) + truth[0]
    error = np.linalg.norm(scaled - truth, axis=1)
    return error.max(), error.mean(), np.median(error)


def chain(tf, use_theta=True):
    """Camera path in the first image's axes (x right, y down), in pixels.

    image_main warps p1 = A (p0 - c) + c + t with A from cv::getRotationMatrix2D(theta), so the camera
    moves by A^-1 (-t). The scale column is a pattern-matching index, not a zoom, and is not used.
    """
    to_first = np.eye(2)
    position = np.zeros(2)
    path = []
    for dx, dy, _, theta, _ in tf:
        theta = theta if use_theta else 0.0
        cos, sin = np.cos(theta), np.sin(theta)
        to_first = to_first @ np.array([[cos, -sin], [sin, cos]])
        position = position - to_first @ np.array([dx, dy])
        path.append(position)
    return np.array(path)


def axis_conventions():
    for swap in (False, True):
        for sx in (1, -1):
            for sy in (1, -1):
                m = np.diag([sx, sy]).astype(float)
                yield m[:, ::-1] if swap else m


def simulated_axes(path, truth):
    """The axis-aligned convention whose first step points along the first true step."""
    step, true_step = path[1] - path[0], truth[1] - truth[0]
    return max(axis_conventions(), key=lambda m: (m @ step) @ true_step)


def run(data, out):
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with open(out / "image_main.log", "w") as log:
        subprocess.run([str(BINARY), str(data), str(out)], cwd=str(out), stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    text = (out / "image_main.log").read_text(errors="replace")
    cpu = float(re.findall(r"each registration spend ([\d.e-]+) s", text)[-1])
    return time.time() - start, cpu


def campus_folder(work):
    """The zip has no imageList.txt or timestamps.txt: make them, with links to the rest."""
    folder = work / "campus_input"
    folder.mkdir()
    (folder / "Images").symlink_to(CAMPUS / "Images")
    (folder / "cam_param.yaml").symlink_to(CAMPUS / "cam_param.yaml")
    names = sorted(p.name for p in (CAMPUS / "Images").iterdir() if p.is_file())
    stamps = [line.split()[0] for line in (CAMPUS / "gt.txt").read_text().splitlines()[1:]]
    (folder / "imageList.txt").write_text("\n".join(names) + "\n")
    (folder / "timestamps.txt").write_text("\n".join(stamps) + "\n")
    return folder


def main():
    work = Path(os.environ.get("OEFMT_OUT") or tempfile.mkdtemp(prefix="oefmt_"))
    jobs = [("circle", ROOT / "dataset" / "circle_dataset"), ("analemma", ROOT / "dataset" / "8_dataset")]
    if (CAMPUS / "gt.txt").is_file():
        jobs.append(("campus", campus_folder(work)))
    else:
        print("[demo] campus: not mounted at %s, skipped" % CAMPUS)

    passed = True
    for name, data in jobs:
        wall, cpu = run(data, work / name)
        truth = np.loadtxt(REFERENCE / (name + "_gt.txt"))
        authors = np.loadtxt(REFERENCE / (name + "_oefmt_fig7.txt"))
        print("[demo] %s: %d frames, %.0f s, %.3f CPU s per registration" % (name, len(truth), wall, cpu))
        print("[demo]   %-28s max %6.2f  mean %6.2f  median %6.2f m" % (("paper table",) + PAPER[name]))
        print("[demo]   %-28s max %6.2f  mean %6.2f  median %6.2f m"
              % (("authors' Fig. 7 curve",) + ate(authors, truth)))
        # The last row is the one judged. "theta ignored" was added after the first run: it follows the
        # step directions of the authors' Fig. 7 curves, while the optimised theta drifts (see REPLICATION_LOG.md).
        for label, filename, use_theta in (
                ("before optimisation", "tf_base.txt", True),
                ("o-eFMT, theta ignored", "tf_opt.txt", False),
                ("o-eFMT (judged)", "tf_opt.txt", True)):
            path = chain(np.loadtxt(work / name / filename), use_theta)
            if len(path) != len(truth):
                sys.exit("[demo] RESULT: FAIL (%s has %d poses, expected %d)" % (name, len(path), len(truth)))
            axes = np.diag([1.0, -1.0]) if name == "campus" else simulated_axes(path, truth)
            path = path @ axes.T
            result = ate(path, truth)
            print("[demo]   %-28s max %6.2f  mean %6.2f  median %6.2f m   axes %s"
                  % ((label,) + result + (axes.astype(int).tolist(),)))
        np.savetxt(work / name / "path_xy.txt", path, fmt="%.4f")
        mean = PAPER[name][1]
        margin = max(0.2 * mean, 0.3)
        good = abs(result[1] - mean) <= margin
        passed = passed and good
        print("[demo]   mean %.2f m, accepted %.2f to %.2f m: %s"
              % (result[1], mean - margin, mean + margin, "ok" if good else "outside"))
    print("[demo] RESULT: %s" % ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
