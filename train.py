"""Fit reference models or train a five-class classifier."""

import argparse
import math
from pathlib import Path

import torch

from bacrs_training.data import CLASSES, read_manifest, read_rgb
from bacrs_training.runtime import (CONDITIONS, NEEDS_OOF, atomic_file, device_for,
                                    main_method, cache_row_keys, model_provider, positive_integer)
from bacrs_training.training import build_oof, fit, read_oof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--train", type=Path, required=True, help="Training CSV")
    common.add_argument("--factory", default="bacrs_model:build", help="Model factory, module:callable")
    common.add_argument("--model-config", type=Path, help="JSON settings for the factory")
    common.add_argument("--output", type=Path, required=True)
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--epochs", type=positive_integer, default=30)
    common.add_argument("--batch-size", type=positive_integer, default=32, help="Effective batch size")
    common.add_argument("--microbatch", type=positive_integer, default=16)
    common.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    commands = parser.add_subparsers(dest="command", required=True)
    references = commands.add_parser("oof", parents=[common], help="Fit three bicubic references")
    references.add_argument("--fold-seed", type=int, default=20261107)
    references.add_argument("--cache-batch", type=positive_integer, default=1)
    student = commands.add_parser("fit", parents=[common], help="Train the selected method")
    student.add_argument("--method", choices=sorted(CONDITIONS), default="bacrs")
    student.add_argument("--oof-cache", type=Path)
    student.add_argument("--time-budget", type=float, metavar="SECONDS", help="Wall-time budget for swinir-vit")
    args = parser.parse_args()
    inputs = [args.train, args.model_config]
    if args.command == "fit":
        if (args.method in NEEDS_OOF) != bool(args.oof_cache):
            parser.error("Supply --oof-cache for bacrs, par and bicubic-bacrs only")
        if args.time_budget is not None and (args.method != "swinir-vit"
                or not math.isfinite(args.time_budget) or args.time_budget <= 0):
            parser.error("--time-budget requires swinir-vit and a positive number of seconds")
        inputs.append(args.oof_cache)
    if any(path and path.resolve() == args.output.resolve() for path in inputs):
        parser.error("Choose an output path separate from the inputs")
    rows = read_manifest(args.train)
    row_keys = cache_row_keys(rows)
    build = model_provider(args.factory, args.model_config)
    device = device_for(args.device)
    cache = None
    if args.command == "fit" and args.oof_cache:
        cache = read_oof(args.oof_cache, len(rows), args.seed, row_keys)
    images = [read_rgb(row) for row in rows]
    if args.command == "oof":
        build_oof(build, rows, images, args, device, row_keys)
    else:
        model, stats = fit(build, args.method, range(len(rows)), rows, images, args,
                           device, cache, args.time_budget)
        weights = {key: value.detach().cpu() for key, value in model.state_dict().items()
                   if not key.startswith("aux_heads.")}
        with atomic_file(args.output, binary=True) as stream:
            torch.save({"model": weights, "method": args.method, "frontend": main_method(args.method),
                        "classes": list(CLASSES), "seed": args.seed, **stats}, stream)
    print(args.output.name)


if __name__ == "__main__":
    main()
