#!/usr/bin/env python
"""Combine the licence-plate datasets into one leakage-free single-class dataset.

Compared with a plain copy this tool:

* drops cross-source duplicates (Vehicle-Registration-Plates-2 is a 416 px re-export of
  License-Plate-Recognition-4: most of its images are the same photos);
* keeps every Roboflow augmentation of a photo in the same split (``train`` wins by default, so
  Roboflow's own split is preserved wherever it is consistent);
* converts polygon / mixed-box labels to plain boxes (ultralytics misreads mixed files);
* never writes outside a fresh output directory and never modifies the sources;
* writes ``manifest.csv``, ``splits/*.txt`` and ``integrity_report.json`` next to the dataset.

Nothing happens at import time: all work is done by ``combine_datasets`` / ``main``.
"""

import argparse
import dataclasses
import json
import os
import re
import shutil
import sys
from collections import Counter

import yaml
from tqdm import tqdm

import dataset_integrity as di

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SPLITS = ("train", "valid", "test")
TARGET_NAME = "license_plate"
# Order = dedup priority: when a photo is in several sources, the first one keeps it.
DEFAULT_SOURCES = [
    os.path.join(REPO_ROOT, "content", "License-Plate-Recognition-4"),
    os.path.join(REPO_ROOT, "content", "License-Plates-of-Vehicles-in-Turkey-150"),
    os.path.join(REPO_ROOT, "content", "Vehicle-Registration-Plates-2"),
]
DEFAULT_RATIOS = (0.87, 0.08, 0.05)  # only used by --split-mode resplit
MANIFEST_HEADER = ["out_path", "source", "source_split", "source_path", "md5", "phash_hex",
                   "group_id", "split", "status", "reason"]


# Known families of this dataset: every file of a family is ONE group, so its images never straddle
# splits and val/test come from different cameras / videos than train. Patterns match the start of
# the file name (Roboflow suffix included); "(?P<family>...)" gives one group per captured value.
DEFAULT_FAMILIES = (
    ("*", r"^xemay", "xemay"),                      # one fixed parking camera (also xemayBigPlate*)
    ("*", r"^CarLongPlate", "CarLongPlate"),        # generated plates on shared templates (also CarLongPlateGen*)
    ("*", r"^(?:crop|rotate|brightness|boder)?(?P<family>(?:quandoi|ngoaigiao)\d+)", "augmented"),
    ("*", r"^(?P<family>IMG_\d+_(?:MOV|MP4))", "video"),                    # Turkey video frames (IMG_0239_mp4-0012, IMG_1295_MOV-0003)
    ("*", r"^(?P<family>Screenshot-\d{4}-\d{2}-\d{2}-at-\d{1,2})[-_]", "screenshot"),  # Turkey screenshots: same date and hour
    ("*", r"^(?P<family>IMG_\d{2})\d{2}(?!\d)", "imgrange"),                # Turkey photos numbered consecutively (IMG_8133, IMG_8134): by hundred
)


def default_integrity():
    return di.IntegrityConfig(split_mode="preserve", ratios=DEFAULT_RATIOS)


def _read_class_names(source_dir):
    yaml_file = os.path.join(source_dir, "data.yaml")
    if not os.path.isfile(yaml_file):
        raise ValueError(f"{source_dir}: data.yaml is required")
    with open(yaml_file, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    names = data.get("names")
    names = [names[k] for k in sorted(names, key=int)] if isinstance(names, dict) else list(names or [])
    nc = int(data.get("nc", len(names)))
    if nc != 1 or len(names) != 1:
        raise ValueError(f"{source_dir}: expected a single-class dataset (nc == 1), got nc={nc}, names={names}")
    return names


def _source_tags(paths, source_names):
    if source_names:
        tags = list(source_names)
        if len(tags) != len(paths):
            raise ValueError("--source-names must give one name per source")
    else:
        tags = [os.path.basename(os.path.normpath(p)) for p in paths]
    tags = [re.sub(r"[^A-Za-z0-9._-]", "_", t) for t in tags]
    if len(set(tags)) != len(tags) or not all(tags):
        raise ValueError(f"source names must be unique and non-empty, got {tags}")
    return tags


def _collect(tags, paths):
    """Images of every source. A source that contributes no image is an error (it would vanish)."""
    items, label_paths, inputs = [], {}, {}
    for tag, source in zip(tags, paths):
        found = di.discover_yolo_layout(source, SPLITS)
        info = {"path": os.path.abspath(source), "layout": found.layout, "images": 0,
                "without_label_skipped": 0, "unreadable": 0}
        if found.unrecognized:
            info["unrecognized_dirs"] = found.unrecognized
            print(f"WARNING: source {tag!r}: image folders not recognised as a split are ignored: {found.unrecognized}")
        for split, img_path, label in found.entries:
            if label is None:
                info["without_label_skipped"] += 1
                continue
            info["images"] += 1
            label_paths[len(items)] = label
            items.append(di.Item(tag, split, img_path))
        if info["images"] == 0:
            if found.entries:
                hint = f" ({info['without_label_skipped']} images found but no label files)"
            elif found.unrecognized:
                hint = f" (image folders not recognised as a split: {found.unrecognized})"
            else:
                hint = ""
            raise ValueError(
                f"source {tag!r} ({source}) contributes 0 images{hint}. Expected <split>/images, "
                "images/<split> or a flat images/ + labels/ layout, with train/valid(val)/test split names.")
        inputs[tag] = info
    return items, label_paths, inputs


def _output_names(items, kept):
    proposed = {i: f"{items[i].source}__{items[i].filename}" for i in kept}
    clashes = Counter(proposed.values())
    for i in kept:
        if clashes[proposed[i]] > 1:
            proposed[i] = f"{items[i].source}__{items[i].split}__{items[i].filename}"
    return proposed


def _read_lines(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read().splitlines()


def _convert_labels(lines):
    """Boxes of one label file as output lines: class forced to 0, anything else dropped."""
    boxes, st = di.normalize_label_lines(lines)
    out, foreign = [], []
    for cls, cx, cy, w, h in boxes:
        if cls != 0:
            foreign.append(cls)
            continue
        out.append(di.format_yolo_box((0, cx, cy, w, h)))
    return out, foreign, st


def combine_datasets(dataset_paths, output_dir, *, source_names=None, integrity=None, overwrite=False, workers=0):
    """Combine single-class YOLO datasets into ``output_dir``.

    Args:
        dataset_paths: source datasets (``<split>/images|labels`` + ``data.yaml`` with ``nc: 1``),
            highest dedup priority first.
        output_dir: new directory (or the output of a previous run, with ``overwrite``).
        source_names: one tag per source; defaults to the directory names.
        integrity: ``dataset_integrity.IntegrityConfig``; default is ``preserve`` ("train wins").
        overwrite: replace the generated files of a previous run.
        workers: processes used for fingerprinting (0 = serial).

    Returns:
        dict: the integrity report that was also written to ``integrity_report.json``.
    """
    paths = [str(p) for p in dataset_paths]
    if not paths:
        raise ValueError("at least one source dataset is required")
    cfg = dataclasses.replace(integrity) if integrity else default_integrity()
    tags = _source_tags(paths, source_names)
    if not cfg.source_priority:
        cfg.source_priority = list(tags)
    for rule_source, _pattern, rule_name in cfg.family_rules:
        if rule_source != "*" and rule_source not in tags:
            raise ValueError(f"family rule {rule_name!r} refers to unknown source {rule_source!r}; sources: {tags}")
    for source in paths:
        _read_class_names(source)  # every source must be single-class
    if not overwrite:  # fail fast; with --overwrite the check runs right before writing
        di.check_output_dir(output_dir, paths, overwrite=False)

    print("Collecting images...")
    items, label_paths, inputs = _collect(tags, paths)
    print(f"Fingerprinting {len(items)} images...")
    readable, unreadable = di.fingerprint_items(items, workers=workers)
    for it in unreadable:
        inputs[it.source]["unreadable"] += 1
    for tag in tags:
        if inputs[tag]["unreadable"] == inputs[tag]["images"]:
            raise ValueError(f"source {tag!r} contributes 0 readable images ({inputs[tag]['images']} unreadable)")
    index_of = {id(it): i for i, it in enumerate(items)}

    grouping = di.build_groups(readable, cfg, workers=workers)
    split_of = di.assign_splits(readable, grouping, cfg.split_mode, cfg.ratios, cfg.seed, SPLITS,
                                max_group_size=cfg.max_group_size)
    leakage = di.leakage_report(readable, split_of, cfg)
    leaked = {s: r for s, r in leakage.items() if r["any"] > 0}
    if leaked:
        raise RuntimeError(f"BUG: the split leaks between train and held-out sets: {leaked}")

    kept = sorted(split_of, key=lambda k: readable[k].sort_key)
    names = _output_names(readable, kept)

    di.check_output_dir(output_dir, paths, overwrite)
    for split in SPLITS:
        os.makedirs(os.path.join(output_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, "labels"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "splits"), exist_ok=True)

    totals = Counter()
    flow = Counter()
    hist = {s: Counter() for s in SPLITS}
    no_boxes = {s: 0 for s in SPLITS}
    split_lists = {s: [] for s in SPLITS}
    for k in tqdm(kept, desc="Writing dataset", disable=None):
        item, split = readable[k], split_of[k]
        out_name = names[k]
        out_lines, foreign, st = _convert_labels(_read_lines(label_paths[index_of[id(item)]]))
        shutil.copyfile(item.path, os.path.join(output_dir, split, "images", out_name))
        with open(os.path.join(output_dir, split, "labels", os.path.splitext(out_name)[0] + ".txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(out_lines) + ("\n" if out_lines else ""))
        split_lists[split].append(f"{split}/images/{out_name}")
        totals["box_lines"] += st["box"]
        totals["polygon_converted"] += st["polygon_converted"]
        totals["mixed_files"] += st["mixed_file"]
        totals["malformed_dropped"] += st["malformed"]
        totals["zero_area_dropped"] += st["zero_area"]
        totals["class_out_of_range_dropped"] += len(foreign)
        flow[(item.source, TARGET_NAME, TARGET_NAME)] += len(out_lines)
        for cls in foreign:
            flow[(item.source, f"class_{cls}", None)] += 1
        hist[split][TARGET_NAME] += len(out_lines)
        no_boxes[split] += 0 if out_lines else 1

    for split in SPLITS:
        with open(os.path.join(output_dir, "splits", f"{split}.txt"), "w", encoding="utf-8") as fh:
            fh.write("".join(f"{p}\n" for p in sorted(split_lists[split])))
    with open(os.path.join(output_dir, "data.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump({"path": os.path.abspath(output_dir), "train": "train/images", "val": "valid/images",
                        "test": "test/images", "nc": 1, "names": [TARGET_NAME]}, fh, sort_keys=False)

    rows = []
    for k in sorted(range(len(readable)), key=lambda q: readable[q].sort_key):
        it = readable[k]
        base = [it.source, it.split, it.path, it.md5, f"{it.phash:016x}", grouping.group_of[k]]
        if k in split_of:
            rows.append([f"{split_of[k]}/images/{names[k]}"] + base + [split_of[k], "kept", ""])
        else:
            rows.append([""] + base + ["", "dropped_dup", grouping.drop_reason[k]])
    di.write_csv(os.path.join(output_dir, "manifest.csv"), MANIFEST_HEADER, rows)

    conflicts = di.find_label_conflicts(readable, grouping, lambda k: 1)  # single class: never conflicts
    split_counts = {s: len(split_lists[s]) for s in SPLITS}
    report = {
        "params": dict(cfg.to_dict(), source_names=tags, split_names=list(SPLITS), tool_version=di.__version__),
        "inputs": inputs,
        "labels": {key: totals[key] for key in ("box_lines", "polygon_converted", "mixed_files", "malformed_dropped",
                                                "zero_area_dropped", "class_out_of_range_dropped")},
        "class_flow": [{"source": s, "source_class": c, "target": t, "count": n}
                       for (s, c, t), n in sorted(flow.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2])))],
        "dedup": {
            "dropped_total": grouping.stats["dropped_total"],
            "dropped_by_source": grouping.stats["dropped_by_source"],
            "cross_source_stem_groups": grouping.stats["cross_source_stem_groups"],
            "cross_source_near_identical_links": grouping.stats["cross_source_near_identical_links"],
            "exact_md5_extra_files": grouping.stats["exact_md5_extra_files"],
        },
        "groups": {"count": grouping.stats["groups"], "max_size": grouping.stats["max_group_size"],
                   "size_hist": grouping.stats["group_size_hist"], "orb": grouping.stats["orb"],
                   "mirror_unconfirmed_grouped": grouping.stats["phash_mirror_unconfirmed"],
                   "families": grouping.stats["families"],
                   "oversize": di.oversize_report(readable, grouping, cfg.max_group_size)},
        "split_counts": split_counts,
        "class_hist": {s: dict(hist[s]) for s in SPLITS},
        "images_without_boxes": no_boxes,
        "label_conflicts": {"components": len(conflicts), "examples": []},
        "leakage": leakage,
    }
    with open(os.path.join(output_dir, di.REPORT_MARKER), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")

    print("\nCombination complete")
    print(f"- images: {sum(split_counts.values())} {split_counts}; dropped duplicates: "
          f"{report['dedup']['dropped_total']} {report['dedup']['dropped_by_source']}")
    print(f"- labels: {report['labels']}")
    print("- leakage (held-out vs train): " + ", ".join(f"{s}: {r['any']}/{r['n']}" for s, r in leakage.items()))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Combina los datasets de placas en uno sin fugas train/valid/test")
    parser.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES,
                        help="Datasets YOLO de una clase; el primero tiene prioridad si una foto está repetida")
    parser.add_argument("--source-names", nargs="+", help="Una etiqueta corta por fuente (por defecto, el nombre del directorio)")
    parser.add_argument("--output-dir", default="data", help="Directorio de salida (nuevo o generado antes con --overwrite)")
    parser.add_argument("--split-mode", choices=["preserve", "resplit"], default="preserve",
                        help="resplit = MODO DE TRABAJO (con las familias de fábrica): reparte por grupo de foto "
                             "(val/test grandes, ~87/8/5 %%). preserve = holdout limpio pequeño (val/test ~1,7 %% del total, "
                             "ruido de ±6 pp en mAP50-95 al 95 %% de confianza): úsalo solo como comprobación de cordura, "
                             "no para elegir entre modelos parecidos")
    parser.add_argument("--ratios", nargs=3, type=float, metavar=("TRAIN", "VALID", "TEST"), default=list(DEFAULT_RATIOS),
                        help="Proporciones para --split-mode resplit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--phash-threshold", type=int, default=4)
    parser.add_argument("--ncc-min", type=float, default=0.95)
    parser.add_argument("--no-stem-dedup", action="store_true", help="Agrupa pero no descarta copias entre fuentes con el mismo stem")
    parser.add_argument("--family", action="append", default=[], metavar="[SOURCE:]NAME=REGEX",
                        help="Los ficheros cuyo nombre case con REGEX son UN grupo (cámara fija, familia de plantillas, vídeo). "
                             "Un grupo (?P<family>...) da un grupo por valor. Repetible; se suma a los de fábrica")
    parser.add_argument("--no-default-families", action="store_true",
                        help="No aplica las familias de fábrica (xemay, CarLongPlate, vídeos y capturas de Turkey...)")
    parser.add_argument("--single-group-source", action="append", default=[], metavar="TAG",
                        help="Trata toda la fuente TAG como un grupo (cámara fija): sus imágenes nunca se reparten entre splits")
    parser.add_argument("--max-group-size", type=int, default=500,
                        help="Los grupos mayores que esto no se parten: con resplit van enteros a train")
    parser.add_argument("--no-orb-link", action="store_true",
                        help="Omite los enlaces ORB que agrupan recortes / marcas de agua / recoloreados (más rápido, más fugas)")
    parser.add_argument("--overwrite", action="store_true", help="Reemplaza los ficheros generados en una ejecución previa")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="Procesos para las huellas (0 = serie)")
    args = parser.parse_args(argv)

    for source in args.sources:
        if not os.path.isdir(source):
            parser.error(f"source directory does not exist: {source}")
    try:
        family_rules = tuple(([] if args.no_default_families else list(DEFAULT_FAMILIES))
                             + [di.parse_family_rule(t) for t in args.family]
                             + [di.parse_family_rule("source=.*", whole_source=tag) for tag in args.single_group_source])
    except ValueError as exc:
        parser.error(str(exc))
    integrity = di.IntegrityConfig(
        family_rules=family_rules,
        max_group_size=args.max_group_size,
        phash_threshold=args.phash_threshold,
        ncc_min=args.ncc_min,
        stem_dedup=not args.no_stem_dedup,
        orb_link=not args.no_orb_link,
        seed=args.seed,
        split_mode=args.split_mode,
        ratios=tuple(args.ratios),
    )
    try:
        combine_datasets(args.sources, args.output_dir, source_names=args.source_names, integrity=integrity,
                         overwrite=args.overwrite, workers=args.workers)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"\nDataset en {args.output_dir} (data.yaml incluido). Para entrenar:")
    print(f"python trainYolov11s.py --data {os.path.abspath(os.path.join(args.output_dir, 'data.yaml'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
