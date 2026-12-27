"""trainYolov11s must fail loudly and never hand back a stale best.pt."""

import json
import os
import runpy
import sys
import time
from types import SimpleNamespace

import pytest

import trainYolov11s as trainer

TRAINER_PATH = trainer.__file__ if trainer.__file__.endswith(".py") else trainer.__file__[:-1]


class FakeRun:
    """Stands in for subprocess.run: records calls and can create the weights ultralytics would."""

    def __init__(self, train_rc=0, val_rc=0, create_best=True, best_age=None):
        self.train_rc, self.val_rc, self.create_best, self.best_age = train_rc, val_rc, create_best, best_age
        self.calls = []

    def __call__(self, cmd, *args, **kwargs):
        self.calls.append((list(cmd), kwargs))
        opts = dict(a.split("=", 1) for a in cmd if "=" in a and not a.startswith("-"))
        is_val = "val" in cmd
        if not is_val and self.train_rc == 0 and self.create_best and "project" in opts:
            weights = os.path.join(opts["project"], opts["name"], "weights")
            os.makedirs(weights, exist_ok=True)
            best = os.path.join(weights, "best.pt")
            with open(best, "wb") as fh:
                fh.write(b"weights")
            if self.best_age is not None:
                old = time.time() - self.best_age
                os.utime(best, (old, old))
        return SimpleNamespace(returncode=self.val_rc if is_val else self.train_rc, stdout="", stderr="")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data.yaml"
    data.write_text("names: [license_plate]\n")
    return SimpleNamespace(tmp=tmp_path, data=str(data), project=str(tmp_path / "proj"))


def install(monkeypatch, fake):
    monkeypatch.setattr(trainer.subprocess, "run", fake)
    return fake


def plant_stale(tmp_path):
    stale = tmp_path / "runs" / "detect" / "train7" / "weights" / "best.pt"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old model")
    return stale


def test_a_failed_run_never_returns_a_stale_best_pt(env, monkeypatch):
    plant_stale(env.tmp)
    install(monkeypatch, FakeRun(train_rc=1))
    with pytest.raises(Exception) as exc:  # no project given: the old code scanned ./runs/detect
        trainer.train_yolov11s(env.data, device="cpu")
    assert exc.type.__name__ == "TrainingFailedError"
    assert "train7" not in str(exc.value)
    assert issubclass(exc.type, RuntimeError)


def test_success_without_weights_is_a_failure(env, monkeypatch):
    install(monkeypatch, FakeRun(create_best=False))
    with pytest.raises(trainer.TrainingFailedError, match="best.pt"):
        trainer.train_yolov11s(env.data, project=env.project, name="r1", device="cpu")


def test_weights_older_than_the_run_are_rejected(env, monkeypatch):
    install(monkeypatch, FakeRun(best_age=3600))
    with pytest.raises(trainer.TrainingFailedError, match="older|stale"):
        trainer.train_yolov11s(env.data, project=env.project, name="r2", device="cpu")


def test_success_returns_the_new_weights_and_validates(env, monkeypatch):
    fake = install(monkeypatch, FakeRun())
    result = trainer.train_yolov11s(env.data, epochs=1, project=env.project, name="r3", device="cpu")
    assert result.save_dir == os.path.join(env.project, "r3")
    assert result.best_weights == os.path.join(env.project, "r3", "weights", "best.pt")
    assert os.path.isfile(result.best_weights) and result.val_ok is True
    train_call, val_call = fake.calls
    assert "mode=val" not in train_call[0] and val_call[0].count("val") == 1
    assert f"name=r3_val" in val_call[0] and f"model={result.best_weights}" in val_call[0]


def test_validation_can_be_skipped(env, monkeypatch):
    fake = install(monkeypatch, FakeRun())
    result = trainer.train_yolov11s(env.data, project=env.project, name="r4", device="cpu", run_val=False)
    assert len(fake.calls) == 1 and result.val_ok is None


def test_command_has_absolute_project_streams_output_and_uses_this_interpreter(env, monkeypatch):
    fake = install(monkeypatch, FakeRun())
    os.makedirs(os.path.join(env.tmp, "rel"))
    trainer.train_yolov11s(os.path.relpath(env.data), project="rel", name="r5", device="cpu", epochs=3, batch_size=8, image_size=320)
    cmd, kwargs = fake.calls[0]
    assert cmd[0] == sys.executable and cmd[1] == "-c" and "entrypoint" in cmd[2]
    assert f"project={os.path.join(env.tmp, 'rel')}" in cmd and "name=r5" in cmd
    assert f"data={env.data}" in cmd  # made absolute
    for flag in ("task=detect", "epochs=3", "batch=8", "imgsz=320", "device=cpu", "exist_ok=False", "model=yolo11s.pt"):
        assert flag in cmd
    assert not {"capture_output", "stdout", "stderr"} & set(kwargs)


def test_default_run_name_is_unique_per_run_and_project_is_inside_the_repo(env, monkeypatch):
    fake = install(monkeypatch, FakeRun())
    trainer.train_yolov11s(env.data, project=env.project, device="cpu", run_val=False)
    name = next(a for a in fake.calls[0][0] if a.startswith("name="))
    assert name.startswith("name=train_") and len(name) > len("name=train_")
    assert trainer.DEFAULT_PROJECT == os.path.join(os.path.dirname(os.path.abspath(trainer.__file__)), "runs", "detect")


def test_missing_data_yaml_raises(env):
    with pytest.raises(FileNotFoundError):
        trainer.train_yolov11s(str(env.tmp / "nope.yaml"), project=env.project)


def argv_for(env, *extra, name="m1"):
    return ["--data", env.data, "--epochs", "1", "--device", "cpu", "--project", env.project, "--name", name, *extra]


def test_main_success_writes_the_result_json(env, monkeypatch):
    install(monkeypatch, FakeRun())
    out = env.tmp / "result.json"
    started = time.time()
    assert trainer.main(argv_for(env, "--result-json", str(out))) == 0
    data = json.loads(out.read_text())
    assert set(data) == {"save_dir", "best_weights", "val_ok", "started", "finished"}
    assert data["best_weights"].endswith(os.path.join("m1", "weights", "best.pt")) and data["val_ok"] is True
    assert os.path.getmtime(data["best_weights"]) >= data["started"] >= started - 1 and data["finished"] >= data["started"]


def test_main_training_failure_exits_1_and_removes_a_stale_result_json(env, monkeypatch, capsys):
    plant_stale(env.tmp)
    install(monkeypatch, FakeRun(train_rc=1))
    out = env.tmp / "result.json"
    out.write_text(json.dumps({"best_weights": "/old/best.pt"}))
    assert trainer.main(argv_for(env, "--result-json", str(out))) == 1
    assert not out.exists()
    captured = capsys.readouterr()
    assert "failed" in (captured.err + captured.out).lower() and "train7" not in captured.out + captured.err


def test_main_validation_failure_exits_3_but_reports_the_weights(env, monkeypatch):
    install(monkeypatch, FakeRun(val_rc=2))
    out = env.tmp / "result.json"
    assert trainer.main(argv_for(env, "--result-json", str(out), name="m3")) == 3
    data = json.loads(out.read_text())
    assert data["val_ok"] is False and os.path.isfile(data["best_weights"])


def test_main_no_val_flag(env, monkeypatch):
    fake = install(monkeypatch, FakeRun())
    assert trainer.main(argv_for(env, "--no-val", name="m4")) == 0 and len(fake.calls) == 1


def test_script_exits_with_the_trainer_status(env, monkeypatch):
    """`python trainYolov11s.py` must propagate failure to the shell (the old script always exited 0)."""
    install(monkeypatch, FakeRun(train_rc=1))
    monkeypatch.setattr(sys, "argv", ["trainYolov11s.py"] + argv_for(env, name="cli1"))
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(TRAINER_PATH, run_name="__main__")
    assert exc.value.code == 1


def test_script_exit_code_0_on_success(env, monkeypatch):
    install(monkeypatch, FakeRun())
    monkeypatch.setattr(sys, "argv", ["trainYolov11s.py"] + argv_for(env, name="cli2"))
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(TRAINER_PATH, run_name="__main__")
    assert exc.value.code == 0


# ------------------------------------------------------------------ round 2: run-name collisions


def test_an_existing_run_directory_fails_fast_before_training(env, monkeypatch):
    fake = install(monkeypatch, FakeRun())
    os.makedirs(os.path.join(env.project, "taken", "weights"))
    with pytest.raises(trainer.TrainingFailedError, match="already exists"):
        trainer.train_yolov11s(env.data, project=env.project, name="taken", device="cpu")
    assert fake.calls == []  # nothing was launched, so no training can be lost


def test_main_reports_a_name_collision_without_training(env, monkeypatch, capsys):
    fake = install(monkeypatch, FakeRun())
    os.makedirs(os.path.join(env.project, "m9"))
    assert trainer.main(argv_for(env, name="m9")) == 1
    assert fake.calls == [] and "already exists" in capsys.readouterr().err


class IncrementingRun(FakeRun):
    """ultralytics with exist_ok=False when the run directory appears during training: it uses name2."""

    def __init__(self, bump_to="2", **kw):
        super().__init__(**kw)
        self.bump_to = bump_to

    def __call__(self, cmd, *args, **kwargs):
        if "val" not in cmd:
            opts = dict(a.split("=", 1) for a in cmd if "=" in a and not a.startswith("-"))
            os.makedirs(os.path.join(opts["project"], opts["name"]), exist_ok=True)  # created by someone else meanwhile
            cmd = [c if not c.startswith("name=") else f"name={opts['name']}{self.bump_to}" for c in cmd]
        return super().__call__(cmd, *args, **kwargs)


def test_a_completed_training_in_an_incremented_directory_is_found_not_lost(env, monkeypatch):
    fake = install(monkeypatch, IncrementingRun())
    result = trainer.train_yolov11s(env.data, project=env.project, name="race", device="cpu")
    assert result.save_dir == os.path.join(env.project, "race2")
    assert result.best_weights == os.path.join(env.project, "race2", "weights", "best.pt")
    assert os.path.isfile(result.best_weights) and result.val_ok is True
    val_cmd = fake.calls[1][0]
    assert "name=race2_val" in val_cmd and f"model={result.best_weights}" in val_cmd


def test_main_json_points_at_the_incremented_directory(env, monkeypatch):
    install(monkeypatch, IncrementingRun(bump_to="3"))
    out = env.tmp / "r.json"
    assert trainer.main(argv_for(env, "--result-json", str(out), name="race")) == 0
    assert json.loads(out.read_text())["best_weights"].endswith(os.path.join("race3", "weights", "best.pt"))


def test_incremented_directories_with_stale_weights_are_not_accepted(env, monkeypatch):
    stale = os.path.join(env.project, "old2", "weights")
    os.makedirs(stale)
    open(os.path.join(stale, "best.pt"), "wb").write(b"old")
    old = time.time() - 3600
    os.utime(os.path.join(stale, "best.pt"), (old, old))
    install(monkeypatch, FakeRun(create_best=False))
    with pytest.raises(trainer.TrainingFailedError, match="best.pt"):
        trainer.train_yolov11s(env.data, project=env.project, name="old", device="cpu")
