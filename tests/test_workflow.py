"""licensePlateWorkflow must use the trainer's result file instead of guessing run directories."""

import json
import os
import sys

import pytest

import licensePlateWorkflow as wf


def test_run_command_streams_when_not_capturing(capfd):
    ok, out = wf.run_command([sys.executable, "-c", "print('hello from child')"], capture=False)
    assert ok is True and out is None
    assert "hello from child" in capfd.readouterr().out


def test_run_command_reports_failure_without_capture():
    ok, _ = wf.run_command([sys.executable, "-c", "import sys; sys.exit(3)"], capture=False)
    assert ok is False


def test_run_command_still_captures_by_default():
    ok, out = wf.run_command([sys.executable, "-c", "print('captured')"])
    assert ok is True and "captured" in out


def test_train_model_streams_and_passes_a_result_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "data.yaml").write_text("names: [license_plate]\n")
    seen = {}

    def fake_run_command(cmd, description=None, capture=True):
        seen.update(cmd=cmd, capture=capture)
        return True, None

    monkeypatch.setattr(wf, "run_command", fake_run_command)
    ok, _ = wf.train_model(epochs=1, batch=2, device="cpu")
    assert ok and seen["capture"] is False
    i = seen["cmd"].index("--result-json")
    assert seen["cmd"][i + 1] == os.path.join(os.path.abspath("runs"), "last_train.json")


def test_read_train_result_returns_the_weights(tmp_path):
    best = tmp_path / "best.pt"
    best.write_bytes(b"x")
    res = tmp_path / "last_train.json"
    res.write_text(json.dumps({"best_weights": str(best), "val_ok": True}))
    assert wf.read_train_result(str(res)) == str(best)


def test_read_train_result_aborts_on_missing_file_or_missing_weights(tmp_path):
    assert wf.read_train_result(str(tmp_path / "missing.json")) is None
    res = tmp_path / "last_train.json"
    res.write_text(json.dumps({"best_weights": str(tmp_path / "gone.pt")}))
    assert wf.read_train_result(str(res)) is None
    res.write_text("not json")
    assert wf.read_train_result(str(res)) is None
