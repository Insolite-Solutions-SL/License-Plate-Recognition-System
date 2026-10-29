"""combineDatasets: leakage-free, deduplicated, single-class, side-effect free."""

import hashlib
import json
import os
import subprocess
import sys

import pytest
import yaml
from PIL import ImageEnhance

import combineDatasets as cd
import dataset_integrity as di
from synth import label_files, photo, read_rows, variant, write_data_yaml, write_item

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = ("train", "valid", "test")
BOX = "0 0.5 0.5 0.3 0.1"


def name(k, tag):
    return f"plate{k:02d}_jpg.rf.{tag}.jpg"


@pytest.fixture
def sources(tmp_path):
    lpr4, turkey, vrp2 = (tmp_path / n for n in ("lpr4", "turkey", "vrp2"))
    write_data_yaml(lpr4, ["License_Plate"])
    write_data_yaml(turkey, ["license plate"])
    write_data_yaml(vrp2, ["License_Plate"])
    for k in range(12):
        base = photo(500 + k)
        split = "train" if k < 8 else "valid" if k < 10 else "test"
        write_item(lpr4, split, name(k, "aa11"), base, [BOX])
        if k < 4:  # a Roboflow augmentation of the same photo
            write_item(lpr4, "train", name(k, "bb22"), ImageEnhance.Brightness(base).enhance(1.15), [BOX])
        # vrp2 re-exports the lpr4 photo (smaller, different augmentation hash), sometimes in another split
        resplit = "train" if k % 2 == 0 else "valid"
        write_item(vrp2, resplit, name(k, "cc33"), variant(base, "stretch"), [BOX])
    write_item(vrp2, "train", "vrp2only_jpg.rf.dd44.jpg", photo(900), [BOX])
    for n in range(6):
        lines = [BOX]
        if n < 2:  # mixed box + polygon files, as in the Turkey export
            lines = [BOX, "0 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4"]
        write_item(turkey, "train" if n < 5 else "valid", f"tr{n:02d}_jpg.rf.ee55.jpg", photo(700 + n), lines)
    return [str(lpr4), str(turkey), str(vrp2)]


def run(sources, out, **kw):
    kw.setdefault("source_names", ["lpr4", "turkey", "vrp2"])
    return cd.combine_datasets(sources, str(out), **kw)


def tree_hashes(root):
    out = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            p = os.path.join(dirpath, f)
            out[os.path.relpath(p, root)] = hashlib.md5(open(p, "rb").read()).hexdigest()
    return out


def images(out):
    return {s: sorted(os.listdir(os.path.join(out, s, "images"))) for s in SPLITS}


def test_importing_the_module_has_no_side_effects(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-c", "import combineDatasets"],
        cwd=tmp_path, env=dict(os.environ, PYTHONPATH=ROOT, PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert os.listdir(tmp_path) == []


def test_default_sources_do_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert all(os.path.isabs(p) for p in cd.DEFAULT_SOURCES)
    assert [os.path.basename(p) for p in cd.DEFAULT_SOURCES] == [
        "License-Plate-Recognition-4", "License-Plates-of-Vehicles-in-Turkey-150", "Vehicle-Registration-Plates-2"]


def test_reexport_is_dropped_and_the_winning_sources_augmentations_are_kept(sources, tmp_path):
    out = tmp_path / "out"
    report = run(sources, out)
    names = [n for lst in images(str(out)).values() for n in lst]
    assert sum(n.startswith("lpr4__") for n in names) == 12 + 4  # every original + its 4 augmentations
    assert not any(n.startswith("vrp2__plate") for n in names)
    assert "vrp2__vrp2only_jpg.rf.dd44.jpg" in names
    assert report["dedup"]["dropped_by_source"] == {"vrp2": 12}
    assert report["inputs"]["vrp2"]["images"] == 13


def test_train_wins_and_there_is_no_leakage(sources, tmp_path):
    out = tmp_path / "out"
    report = run(sources, out)
    where = {n.split("__", 1)[1]: s for s, lst in images(str(out)).items() for n in lst}
    # the augmentation (train) and the original (train) stay together; lpr4's own valid/test split is kept
    assert where[name(0, "aa11")] == where[name(0, "bb22")] == "train"
    assert where[name(8, "aa11")] == "valid" and where[name(11, "aa11")] == "test"
    assert all(r["any"] == 0 for r in report["leakage"].values())
    assert report["params"]["split_mode"] == "preserve"


def test_polygon_and_mixed_labels_become_plain_boxes(sources, tmp_path):
    out = tmp_path / "out"
    report = run(sources, out)
    for path in label_files(str(out)):
        assert all(len(r) == 5 and r[0] == "0" for r in read_rows(path)), path
    assert report["labels"]["mixed_files"] == 2 and report["labels"]["polygon_converted"] == 2
    mixed = [p for p in label_files(str(out)) if os.path.basename(p).startswith("turkey__tr00")]
    assert len(read_rows(mixed[0])) == 2


def test_two_runs_are_byte_identical(sources, tmp_path):
    run(sources, tmp_path / "one")
    run(sources, tmp_path / "two")
    for rel in ("manifest.csv", "splits/train.txt", "splits/valid.txt", "splits/test.txt"):
        assert (tmp_path / "one" / rel).read_bytes() == (tmp_path / "two" / rel).read_bytes(), rel


def test_resplit_mode_is_seeded_and_group_aware(sources, tmp_path):
    cfg = di.IntegrityConfig(split_mode="resplit", ratios=(0.6, 0.2, 0.2), seed=5)
    run(sources, tmp_path / "a", integrity=cfg)
    run(sources, tmp_path / "b", integrity=cfg)
    assert (tmp_path / "a" / "splits" / "test.txt").read_bytes() == (tmp_path / "b" / "splits" / "test.txt").read_bytes()
    assert all(r["any"] == 0 for r in json.load(open(tmp_path / "a" / "integrity_report.json"))["leakage"].values())


def test_sources_are_never_modified(sources, tmp_path):
    before = [tree_hashes(s) for s in sources]
    run(sources, tmp_path / "out")
    assert [tree_hashes(s) for s in sources] == before


def test_non_empty_or_overlapping_output_is_refused(sources, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.txt").write_text("old")
    with pytest.raises(ValueError, match="not empty"):
        run(sources, out)
    with pytest.raises(ValueError, match="not generated"):
        run(sources, out, overwrite=True)
    with pytest.raises(ValueError, match="overlaps"):
        run(sources, os.path.join(sources[0], "combined"))
    assert (out / "old.txt").read_text() == "old" and sorted(os.listdir(out)) == ["old.txt"]
    fresh = tmp_path / "fresh"
    run(sources, fresh)
    first = (fresh / "manifest.csv").read_bytes()
    run(sources, fresh, overwrite=True)
    assert (fresh / "manifest.csv").read_bytes() == first


def test_data_yaml_is_single_class_with_an_absolute_path(sources, tmp_path):
    out = tmp_path / "out"
    run(sources, out)
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["nc"] == 1 and data["names"] == ["license_plate"]
    assert os.path.abspath(out) == data["path"] and (data["train"], data["val"], data["test"]) == (
        "train/images", "valid/images", "test/images")


def test_multi_class_sources_are_rejected(sources, tmp_path):
    bad = tmp_path / "multi"
    write_data_yaml(bad, ["plate", "car"])
    with pytest.raises(ValueError, match="nc == 1"):
        run(sources + [str(bad)], tmp_path / "out", source_names=["a", "b", "c", "d"])
    assert not (tmp_path / "out").exists()


def test_foreign_class_ids_are_dropped_and_counted(tmp_path):
    src = tmp_path / "s"
    write_data_yaml(src, ["License_Plate"])
    write_item(src, "train", "a.jpg", photo(1), [BOX, "1 0.5 0.5 0.2 0.2"])
    report = cd.combine_datasets([str(src)], str(tmp_path / "out"), source_names=["s"])
    assert report["labels"]["class_out_of_range_dropped"] == 1
    assert any(r["target"] is None for r in report["class_flow"])


def test_cli_refuses_an_existing_output_directory(sources, tmp_path, capsys):
    out = tmp_path / "data"
    out.mkdir()
    (out / "data.yaml").write_text("old")
    argv = ["--sources", *sources, "--source-names", "lpr4", "turkey", "vrp2", "--output-dir", str(out), "--workers", "0"]
    with pytest.raises(SystemExit) as exc:
        cd.main(argv)
    assert exc.value.code != 0 and "not empty" in capsys.readouterr().err
    assert (out / "data.yaml").read_text() == "old"
    assert cd.main(argv[:-4] + ["--output-dir", str(tmp_path / "new"), "--workers", "0", "--seed", "3"]) == 0


# ------------------------------------------------------------------ round 2: ORB links, layouts, empty sources

from synth import crop_zoom, rich_photo  # noqa: E402


def test_orb_links_keep_a_crop_in_the_split_of_its_original(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        write_data_yaml(root, ["plate"])
    base = rich_photo(1)
    write_item(a, "train", "scene_jpg.rf.aa11.jpg", base, [BOX])
    write_item(b, "test", "other_name_jpg.rf.bb22.jpg", crop_zoom(base), [BOX])  # a different crop of the same photo
    for k in range(3):
        write_item(b, "test", f"t{k}_jpg.rf.cc33.jpg", rich_photo(50 + k), [BOX])
    on = tmp_path / "on"
    off = tmp_path / "off"
    report = cd.combine_datasets([str(a), str(b)], str(on), source_names=["a", "b"])
    cd.combine_datasets([str(a), str(b)], str(off), source_names=["a", "b"], integrity=di.IntegrityConfig(split_mode="preserve", orb_link=False))
    where_on = {n: s for s in SPLITS for n in os.listdir(on / s / "images")}
    where_off = {n: s for s in SPLITS for n in os.listdir(off / s / "images")}
    assert where_on["b__other_name_jpg.rf.bb22.jpg"] == where_on["a__scene_jpg.rf.aa11.jpg"] == "train"
    assert where_off["b__other_name_jpg.rf.bb22.jpg"] == "test"
    assert report["groups"]["orb"]["linked"] >= 1 and report["params"]["orb_link"] is True


def test_cli_no_orb_link_flag(sources, tmp_path):
    out = tmp_path / "out"
    assert cd.main(["--sources", *sources, "--source-names", "lpr4", "turkey", "vrp2", "--output-dir", str(out), "--workers", "0",
                    "--no-orb-link"]) == 0
    assert json.load(open(out / "integrity_report.json"))["params"]["orb_link"] is False


def test_val_inverted_and_flat_sources_are_read(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for root in (a, b, c):
        write_data_yaml(root, ["plate"])
    write_item(a, "train", "a0_jpg.rf.aa11.jpg", photo(1), [BOX])
    write_item(a, "val", "a1_jpg.rf.bb22.jpg", photo(2), [BOX])
    for k in range(2):
        for part, name in (("images", f"b{k}.jpg"), ("labels", f"b{k}.txt")):
            (b / part / "train").mkdir(parents=True, exist_ok=True)
        photo(10 + k).convert("RGB").save(b / "images" / "train" / f"b{k}.jpg")
        (b / "labels" / "train" / f"b{k}.txt").write_text(BOX + "\n")
    (c / "images").mkdir()
    (c / "labels").mkdir()
    for k in range(3):
        photo(20 + k).convert("RGB").save(c / "images" / f"c{k}.jpg")
        (c / "labels" / f"c{k}.txt").write_text(BOX + "\n")
    report = cd.combine_datasets([str(a), str(b), str(c)], str(tmp_path / "out"), source_names=["a", "b", "c"],
                                 integrity=di.IntegrityConfig(split_mode="resplit", orb_link=False, seed=2))
    assert {k: v["layout"] for k, v in report["inputs"].items()} == {"a": "standard", "b": "inverted", "c": "flat"}
    assert {k: v["images"] for k, v in report["inputs"].items()} == {"a": 2, "b": 2, "c": 3}
    assert sum(report["split_counts"].values()) == 7


def test_a_source_that_contributes_no_images_is_an_error(sources, tmp_path, capsys):
    empty = tmp_path / "empty"
    write_data_yaml(empty, ["plate"])
    write_item(empty, "extra", "z.jpg", photo(5), [BOX])
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="contributes 0 images") as exc:
        cd.combine_datasets(sources + [str(empty)], str(out), source_names=["lpr4", "turkey", "vrp2", "empty"])
    assert "empty" in str(exc.value) and "extra" in str(exc.value) and not out.exists()
    with pytest.raises(SystemExit) as sysexit:
        cd.main(["--sources", *sources, str(empty), "--output-dir", str(out), "--workers", "0"])
    assert sysexit.value.code != 0 and "contributes 0 images" in capsys.readouterr().err and not out.exists()


def test_a_source_without_label_files_names_the_reason(sources, tmp_path):
    bare = tmp_path / "bare"
    write_data_yaml(bare, ["plate"])
    write_item(bare, "train", "z.jpg", photo(5), [], with_label=False)
    with pytest.raises(ValueError, match="no label"):
        cd.combine_datasets(sources + [str(bare)], str(tmp_path / "out"), source_names=["lpr4", "turkey", "vrp2", "bare"])
