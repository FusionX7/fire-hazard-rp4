"""The scripts that put the project on the Pi, and the check they end with."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fire_hazard_cnn import check_setup
from fire_hazard_cnn.alarm import Detection
from fire_hazard_cnn.settings import PROJECT_DIR

PICTURE = np.zeros((720, 1280, 3), np.uint8)


# the check -------------------------------------------------------------------

@pytest.fixture
def working(monkeypatch):
    """Every part works. Tests then break one."""
    def model(path, confidence):
        found = iter([kinds for kinds in check_setup.EXPECTED.values() for _ in range(5)])
        return lambda picture: [Detection(kind, 0.9, (0, 0, 1, 1)) for kind in next(found)]

    monkeypatch.setattr(check_setup, "check_settings", lambda: "fine")
    monkeypatch.setitem(check_setup.CHECKS, "settings", lambda: "fine")
    monkeypatch.setitem(check_setup.CHECKS, "folders", lambda: "fine")
    monkeypatch.setitem(check_setup.CHECKS, "telegram", lambda: "@test_bot")
    monkeypatch.setattr(check_setup, "Model", model)
    monkeypatch.setattr(check_setup.cv2, "imread", lambda path: PICTURE)
    monkeypatch.setattr(check_setup, "iter_live", lambda source, fps: (frame for frame in [(0.0, None), (1.0, PICTURE)]))
    monkeypatch.setattr(check_setup, "CAMERA_WAIT_S", 5)


def run_check(capsys):
    with pytest.raises(SystemExit) as e:
        check_setup.main()
    return e.value.code, capsys.readouterr().out


def test_all_is_well(working, capsys):
    code, out = run_check(capsys)
    assert code == 0, out
    assert "Everything works." in out
    assert "camera: picam, 1280x720" in out
    assert "NOT OK" not in out


def test_model_that_finds_something_else_is_not_ok(working, monkeypatch, capsys):
    monkeypatch.setattr(check_setup, "Model", lambda path, confidence: lambda picture: [])
    code, out = run_check(capsys)
    assert code == 1
    assert "NOT OK  model: found nothing in AoF07722.jpg" in out
    assert "OK      camera" in out  # the rest is still checked


@pytest.mark.parametrize("frames, words", [
    ([(0.0, None)] * 3, "no picture from picam"),
    ([], "picam stopped"),
])
def test_camera_without_pictures_is_not_ok(working, monkeypatch, capsys, frames, words):
    monkeypatch.setattr(check_setup, "CAMERA_WAIT_S", -1)
    monkeypatch.setattr(check_setup, "iter_live", lambda source, fps: (frame for frame in frames))
    code, out = run_check(capsys)
    assert code == 1
    assert words in out


def test_missing_picture_is_explained(working, monkeypatch, capsys):
    monkeypatch.setattr(check_setup.cv2, "imread", lambda path: None)
    assert "deploy/to_pi.sh" in run_check(capsys)[1]


# copying to the Pi -----------------------------------------------------------

@pytest.fixture
def mac(tmp_path):
    """A copy of the project with stand-ins for the big and secret files, and a pretend ssh."""
    project = tmp_path / "my project"  # with a space, like the real one
    project.mkdir()
    for name in ("deploy", "src"):
        shutil.copytree(PROJECT_DIR / name, project / name)
    (project / "deploy/install.sh").write_text("echo installed >> ran\n")
    for name in ("pyproject.toml", "uv.lock", ".python-version", "README.md", "settings.toml", "secrets.toml",
                 "runs/yolo26n_dfire_int8/weights/best_int8.tflite", "runs/yolo26n_dfire/weights/best.pt",
                 *(f"data/d-fire/data/test/images/{n}.jpg" for n in (*check_setup.EXPECTED, "AoF00001"))):
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"stand-in for {name}")
    (project / "src/fire_hazard_cnn/__pycache__").mkdir(exist_ok=True)
    (project / "secrets.toml").chmod(0o600)

    pi = tmp_path / "pi"
    (pi / "fire-hazard/runs/detector/data").mkdir(parents=True)
    (pi / "fire-hazard/runs/detector/data/labels.jsonl").write_text("from the Pi")
    ssh = tmp_path / "bin/ssh"
    ssh.parent.mkdir()
    # Runs the command here, in the pretend Pi's home folder.
    ssh.write_text(f"#!/bin/bash\necho $1 >> '{pi}/asked'\nshift\ncd '{pi}'\nexec bash -c \"$*\"\n")
    ssh.chmod(0o755)

    def to_pi(*args):
        env = {**os.environ, "PATH": f"{ssh.parent}:{os.environ['PATH']}"}
        return subprocess.run([str(project / "deploy/to_pi.sh"), *args], env=env, capture_output=True, text=True,
                              timeout=60, check=False)

    return project, pi, to_pi


def test_copies_what_the_pi_needs_and_nothing_else(mac):
    _, pi, to_pi = mac
    done = to_pi("someone@pi")
    assert done.returncode == 0, done.stderr

    copied = {str(p.relative_to(pi / "fire-hazard")) for p in (pi / "fire-hazard").rglob("*") if p.is_file()}
    assert {"settings.toml", "secrets.toml", "uv.lock", ".python-version", "deploy/install.sh",
            "src/fire_hazard_cnn/detector.py", "runs/yolo26n_dfire_int8/weights/best_int8.tflite",
            *(f"data/d-fire/data/test/images/{name}.jpg" for name in check_setup.EXPECTED)} <= copied
    assert not [name for name in copied if "__pycache__" in name or name.endswith(".pt") or "AoF00001" in name]
    assert (pi / "fire-hazard/secrets.toml").stat().st_mode & 0o777 == 0o600
    assert (pi / "fire-hazard/runs/detector/data/labels.jsonl").read_text() == "from the Pi"
    assert (pi / "ran").read_text() == "installed\n"
    assert (pi / "asked").read_text() == "someone@pi\n"  # one connection, so one password


def test_says_what_is_missing_before_copying_anything(mac):
    project, pi, to_pi = mac
    (project / "secrets.toml").unlink()
    done = to_pi("someone@pi")
    assert done.returncode == 1
    assert "secrets.toml is missing" in done.stderr
    assert not (pi / "fire-hazard/src").exists()
    assert to_pi().returncode == 2


def test_install_refuses_the_wrong_computer(tmp_path):
    uname = tmp_path / "uname"
    uname.write_text("#!/bin/sh\necho Darwin arm64\n")
    uname.chmod(0o755)
    done = subprocess.run(["bash", str(PROJECT_DIR / "deploy/install.sh")], capture_output=True, text=True, check=False,
                          env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"})
    assert done.returncode == 1
    assert "Raspberry Pi" in done.stderr


def test_pi_and_mac_check_the_same_pictures():
    script = Path(PROJECT_DIR / "deploy/to_pi.sh").read_text()
    assert all(f"{name}.jpg" in script for name in check_setup.EXPECTED)
