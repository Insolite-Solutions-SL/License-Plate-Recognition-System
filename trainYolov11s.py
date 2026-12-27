#!/usr/bin/env python
"""Train a YOLOv11s licence-plate detector with ultralytics.

The run directory is chosen explicitly (``project/name``), the ultralytics output is streamed to
the terminal, and the script only reports success when the training process exited with 0 AND a
``best.pt`` written by THIS run exists in that directory. It never searches ``runs/`` for "the
newest" weights, so a failed run can no longer hand back an older model.

Exit codes: 0 = trained and validated, 1 = training failed, 3 = trained but validation failed.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROJECT = os.path.join(REPO_ROOT, "runs", "detect")

EXIT_OK = 0
EXIT_TRAINING_FAILED = 1
EXIT_VALIDATION_FAILED = 3

# The "yolo" console script can be missing or point at another environment; this always runs
# the ultralytics installed for the current interpreter.
_LAUNCHER = [sys.executable, "-c", "from ultralytics.cfg import entrypoint; entrypoint()"]


class TrainingFailedError(RuntimeError):
    """Training did not produce trustworthy weights."""


@dataclass
class TrainResult:
    save_dir: str
    best_weights: str
    val_ok: Optional[bool]  # None when validation was skipped


def build_train_command(
    data_path: str,
    epochs: int,
    batch_size: int,
    image_size: int,
    device: str,
    model: str,
    project: str,
    name: str,
) -> List[str]:
    """Command line of the training run (``project`` and ``data_path`` are made absolute)."""
    return _LAUNCHER + [
        "train",
        "task=detect",
        f"model={model}",
        f"data={os.path.abspath(data_path)}",
        f"epochs={epochs}",
        f"batch={batch_size}",
        f"imgsz={image_size}",
        f"device={device}",
        f"project={os.path.abspath(project)}",
        f"name={name}",
        "exist_ok=False",
        "save=True",
        "val=True",
        "plots=True",
    ]


def build_val_command(
    best_weights: str, data_path: str, device: str, project: str, name: str
) -> List[str]:
    """Command line of the validation run on the freshly trained weights."""
    return _LAUNCHER + [
        "val",
        "task=detect",
        f"model={best_weights}",
        f"data={os.path.abspath(data_path)}",
        f"device={device}",
        "save_json=True",
        "plots=True",
        f"project={os.path.abspath(project)}",
        f"name={name}",
        "exist_ok=False",
    ]


def _resolve_run_dir(project: str, name: str, started: float) -> str:
    """Directory that holds the weights this run wrote.

    Normally ``project/name``. If the name was taken while training ran, ultralytics writes to
    ``project/name2``, ``name3``...: the newest of those with weights newer than ``started`` is
    used, so a finished training is never lost to a name clash.
    """
    exact = os.path.join(project, name)
    fresh = []
    if os.path.isdir(project):
        for entry in os.listdir(project):
            match = re.fullmatch(re.escape(name) + r"(\d*)", entry)
            best = os.path.join(project, entry, "weights", "best.pt")
            if match and os.path.isfile(best) and os.path.getmtime(best) >= started:
                fresh.append((os.path.getmtime(best), int(match.group(1) or 0), os.path.join(project, entry)))
    if not fresh or exact in [f[2] for f in fresh]:
        return exact
    chosen = max(fresh)[2]
    print(f"Note: ultralytics wrote the run to {chosen} instead of {exact}", flush=True)
    return chosen


def train_yolov11s(
    data_path,
    epochs=20,
    batch_size=16,
    image_size=640,
    device="0",
    model="yolo11s.pt",
    project=DEFAULT_PROJECT,
    name=None,
    run_val=True,
) -> TrainResult:
    """Train a detector and return where its weights are.

    Args:
        data_path: ``data.yaml`` of the dataset.
        epochs, batch_size, image_size, device, model: usual ultralytics settings.
        project: directory that receives the run (absolute or relative to the CWD).
        name: run name; defaults to a unique ``train_<timestamp>``.
        run_val: validate the new weights afterwards.

    Raises:
        FileNotFoundError: ``data_path`` does not exist.
        TrainingFailedError: ``project/name`` already exists (nothing is launched), ultralytics
            exited with an error, or no fresh ``best.pt`` exists in the run directory.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"No se encontró el archivo data.yaml en {data_path}")
    project = os.path.abspath(project)
    name = name or datetime.now().strftime("train_%Y%m%d-%H%M%S")
    if os.path.exists(os.path.join(project, name)):
        raise TrainingFailedError(
            f"run directory {os.path.join(project, name)} already exists; choose another --name "
            "(ultralytics would silently write to a numbered sibling)"
        )

    started = time.time()
    cmd = build_train_command(data_path, epochs, batch_size, image_size, device, model, project, name)
    print(f"Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd)  # no capture: the output streams to the terminal
    if proc.returncode != 0:
        raise TrainingFailedError(f"ultralytics exited with {proc.returncode}")

    save_dir = _resolve_run_dir(project, name, started)
    best = os.path.join(save_dir, "weights", "best.pt")
    if not os.path.isfile(best):
        raise TrainingFailedError(f"training reported success but {best} does not exist")
    if os.path.commonpath([os.path.realpath(best), os.path.realpath(save_dir)]) != os.path.realpath(save_dir):
        raise TrainingFailedError(f"{best} is not inside the run directory {save_dir}")
    if os.path.getmtime(best) < started:
        raise TrainingFailedError(f"{best} is older than this run (stale weights); refusing to use it")

    val_ok = None
    if run_val:
        val_cmd = build_val_command(best, data_path, device, project, f"{os.path.basename(save_dir)}_val")
        print(f"\nValidating: {' '.join(val_cmd)}", flush=True)
        val_ok = subprocess.run(val_cmd).returncode == 0
        if not val_ok:
            print("Validation of the trained weights FAILED", file=sys.stderr)
    print(f"\nTraining finished. Best weights: {best}")
    return TrainResult(save_dir=save_dir, best_weights=best, val_ok=val_ok)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Entrenar modelo YOLOv11s para detección de placas")
    parser.add_argument("--data", type=str, default="data/data.yaml", help="Ruta al archivo data.yaml")
    parser.add_argument("--epochs", type=int, default=20, help="Número de épocas para entrenar")
    parser.add_argument("--batch", type=int, default=16, help="Tamaño del batch para entrenar")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamaño de las imágenes (cuadrado)")
    parser.add_argument(
        "--device", type=str, default="0", help="Dispositivo ('0' para primera GPU, 'cpu', 'mps')"
    )
    parser.add_argument("--model", type=str, default="yolo11s.pt", help="Pesos iniciales")
    parser.add_argument("--project", type=str, default=DEFAULT_PROJECT, help="Directorio que recibe la ejecución")
    parser.add_argument("--name", type=str, default=None, help="Nombre de la ejecución (por defecto train_<fecha>)")
    parser.add_argument("--no-val", action="store_true", help="No validar tras entrenar")
    parser.add_argument("--result-json", type=str, default=None, help="Escribe aquí el resultado (rutas, val_ok)")
    args = parser.parse_args(argv)

    if args.result_json and os.path.exists(args.result_json):
        os.remove(args.result_json)  # a stale result must never survive a failed run

    print("Iniciando entrenamiento de YOLOv11s para detección de placas de matrícula")
    print(f"Archivo de datos: {args.data}")
    print(f"Épocas: {args.epochs} | Batch: {args.batch} | Imagen: {args.imgsz}x{args.imgsz} | Dispositivo: {args.device}")
    print("-" * 50, flush=True)

    started = time.time()
    try:
        result = train_yolov11s(
            data_path=args.data,
            epochs=args.epochs,
            batch_size=args.batch,
            image_size=args.imgsz,
            device=args.device,
            model=args.model,
            project=args.project,
            name=args.name,
            run_val=not args.no_val,
        )
    except (TrainingFailedError, FileNotFoundError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return EXIT_TRAINING_FAILED

    if args.result_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.result_json)), exist_ok=True)
        with open(args.result_json, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "save_dir": result.save_dir,
                    "best_weights": result.best_weights,
                    "val_ok": result.val_ok,
                    "started": started,
                    "finished": time.time(),
                },
                fh,
                indent=2,
            )
    return EXIT_VALIDATION_FAILED if result.val_ok is False else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
