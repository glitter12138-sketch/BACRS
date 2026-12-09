"""Evaluate five-class predictions on paired clean and blurred views."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from bacrs_training.data import (CLASSES, CONDITIONS, REPORT_CLASSES, blur, low_resolution,
                                 read_manifest, read_rgb, references)
from bacrs_training.runtime import atomic_file, device_for, model_provider, positive_integer


@torch.inference_mode()
def predict(model, rows, batch_size, device):
    logits = np.empty((len(rows), len(CONDITIONS), len(CLASSES)), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        part = rows[start:start + batch_size]
        reference = references((read_rgb(row) for row in part), [0] * len(part), device)
        clean = low_resolution(reference)
        for domain, low in enumerate((clean, blur(clean))):
            scores = model(low)["logits"]
            if scores.shape != (len(part), len(CLASSES)) or not torch.isfinite(scores).all():
                raise ValueError("Expected five finite classifier logits for every crop")
            logits[start:start + len(part), domain] = scores.float().cpu().numpy()
    return logits


def metrics(labels, predicted):
    n = len(CLASSES)
    counts = np.bincount(n * labels + predicted, minlength=n * n).reshape(n, n)
    support = counts.sum(1)
    assigned = counts.sum(0)
    tp = counts.diagonal()
    precision = tp / np.maximum(assigned, 1)
    recall = tp / np.maximum(support, 1)
    f1 = 2 * tp / np.maximum(support + assigned, 1)
    order = [CLASSES.index(name) for name in REPORT_CLASSES]
    return {
        "accuracy": float(tp.sum() / counts.sum()), "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "matrix_classes": list(REPORT_CLASSES), "confusion_true_by_pred": counts[np.ix_(order, order)].tolist(),
        "per_class": {CLASSES[i]: {"support": int(support[i]), "precision": float(precision[i]),
                                   "recall": float(recall[i]), "f1": float(f1[i])} for i in order},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True, help="Evaluation CSV")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--factory", default="bacrs_model:build", help="Model factory, module:callable")
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--frontend", choices=("swinir-vit", "bicubic-vit"), help="Frontend for an external checkpoint")
    parser.add_argument("--seed", type=int, help="Initialization seed for an external checkpoint")
    parser.add_argument("--batch-size", type=positive_integer, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--metrics", type=Path, help="Write metrics as JSON")
    parser.add_argument("--predictions", type=Path, help="Write per-crop probabilities as CSV")
    args = parser.parse_args()
    inputs = {p.resolve() for p in (args.test, args.checkpoint, args.model_config) if p}
    outputs = [p.resolve() for p in (args.predictions, args.metrics) if p]
    if len(outputs) != len(set(outputs)) or inputs.intersection(outputs):
        parser.error("Choose distinct input and output paths")
    rows = read_manifest(args.test)
    device = device_for(args.device)
    build = model_provider(args.factory, args.model_config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "classes" in checkpoint and tuple(checkpoint["classes"]) != CLASSES:
        raise ValueError("Expected model logit order NEU, LYM, BAS, MON, EOS")
    weights = checkpoint["model"]
    frontend = args.frontend or checkpoint.get("frontend")
    if frontend is None:
        frontend = "swinir-vit" if any(key.startswith("sr.") for key in weights) else "bicubic-vit"
    seed = args.seed if args.seed is not None else checkpoint.get("seed", 42)
    model = build(frontend, seed, "test")
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    logits = predict(model, rows, args.batch_size, device)
    labels = np.asarray([row.label for row in rows])
    predicted = logits.argmax(axis=-1)
    results = {name: metrics(labels, predicted[:, i]) for i, name in enumerate(CONDITIONS)}
    results["condition_mean"] = {key: (results["clean"][key] + results["blur"][key]) / 2
                                 for key in ("accuracy", "macro_f1", "balanced_accuracy")}
    report = json.dumps(results, indent=2, allow_nan=False)
    if args.metrics:
        with atomic_file(args.metrics) as stream:
            print(report, file=stream)
        print(args.metrics.name)
    else:
        print(report)
    if args.predictions:
        probabilities = torch.from_numpy(logits).softmax(-1).numpy()
        order = [CLASSES.index(name) for name in REPORT_CLASSES]
        with atomic_file(args.predictions) as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "condition", "true", "predicted", *[f"p_{c}" for c in REPORT_CLASSES]])
            for i, row in enumerate(rows):
                for d, name in enumerate(CONDITIONS):
                    writer.writerow([row.name, name, CLASSES[row.label], CLASSES[predicted[i, d]],
                                     *probabilities[i, d, order].tolist()])
        print(args.predictions.name)


if __name__ == "__main__":
    main()
