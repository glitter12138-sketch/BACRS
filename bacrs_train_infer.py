"""Bind image IDs, train OOF references or students, and evaluate a final classifier."""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import random
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from bacrs_model import RESIDUAL


CLASSES = ("NEU", "LYM", "BAS", "MON", "EOS")


REPORT_CLASSES = ("NEU", "LYM", "MON", "EOS", "BAS")


CONDITIONS = ("clean", "blur")


DATASET_CLASSES = {"inhouse": CLASSES, "raabin": CLASSES, "pbc": REPORT_CLASSES}


@dataclass(frozen=True)
class Crop:
    path: Path
    label: int
    name: str
    group: str
    index: int
    fold: int | None


def read_manifest(path, classes=CLASSES):
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("The CSV must contain path and label columns")
        for position, row in enumerate(reader):
            try:
                filename = row["path"].strip()
                if not filename or Path(filename).is_absolute() or PureWindowsPath(filename).anchor:
                    raise ValueError("Use an image path relative to the CSV")
                label = classes.index(row["label"].strip().upper())
                index = int(row.get("cache_index") or position)
                fold = int(row["fold"]) if row.get("fold") else None
                if index < 0 or (fold is not None and fold not in (0, 1, 2)):
                    raise ValueError("Expected a nonnegative cache_index and fold 0, 1 or 2")
                rows.append(Crop(path.parent / filename, label, row.get("id") or filename,
                                 (row.get("group") or "").strip(), index, fold))
            except (ValueError, AttributeError) as exc:
                raise ValueError(f"{path}, CSV row {reader.line_num}: {exc}") from exc
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def reference_folds(rows, seed):
    groups = [row.group for row in rows]
    if any(row.fold is not None for row in rows):
        if any(row.fold is None for row in rows):
            raise ValueError("Fill the fold column for every training row")
        folds = np.array([row.fold for row in rows], dtype=np.int64)
        by_group = {}
        for group, fold in zip(groups, folds):
            if group and by_group.setdefault(group, fold) != fold:
                raise ValueError("Each group must have one fold assignment")
    else:
        if not all(groups) or len(set(groups)) < 3:
            raise ValueError("Supply at least three groups or a complete fold column")
        labels = [row.label for row in rows]
        from sklearn.model_selection import StratifiedGroupKFold
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        folds = np.full(len(rows), -1, dtype=np.int64)
        for fold, (_, held) in enumerate(splitter.split(np.zeros(len(rows)), labels, groups)):
            folds[held] = fold
    if set(folds) != {0, 1, 2}:
        raise ValueError("All three folds need held-out samples")
    for fold in range(3):
        if len({row.label for row, f in zip(rows, folds) if f != fold}) != len(CLASSES):
            raise ValueError(f"The fitting portion of fold {fold} needs all five classes")
    return folds


def training_view(seed, epoch, index):
    code = (seed * 73856093 + epoch * 19349663 + index * 83492791) & 0xFFFFFFFF
    return code % 8, (index + epoch) % 2


def read_rgb(row):
    if row.path.suffix.lower() == ".npy":
        image = np.load(row.path, mmap_mode="r", allow_pickle=False)[row.index]
        if image.shape != (224, 224, 3) or image.dtype != np.uint8:
            raise ValueError("Expected a uint8 RGB reference bank at 224 x 224")
        return image.copy()
    with Image.open(row.path) as image:
        return np.asarray(image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC))


def references(images, codes, device):
    arrays = []
    for rgb, code in zip(images, codes, strict=True):
        rgb = np.rot90(rgb, int(code) % 4)
        if int(code) >= 4:
            rgb = rgb[:, ::-1]
        arrays.append(rgb)
    batch = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
    return batch.to(device=device, dtype=torch.float32).div_(255)


def low_resolution(reference):
    return F.interpolate(reference, (56, 56), mode="bicubic", align_corners=False,
                         antialias=True).clamp(0, 1)


def blur(low):
    axis = torch.arange(-2, 3, device=low.device, dtype=low.dtype)
    kernel = torch.exp(-axis.square() / (2 * 0.6**2))
    kernel = kernel / kernel.sum()
    kernel_2d = torch.outer(kernel, kernel).expand(3, 1, 5, 5)
    return F.conv2d(F.pad(low, (2, 2, 2, 2), mode="reflect"), kernel_2d,
                    groups=3).clamp(0, 1)


METHOD_CODES = {"bicubic-vit": "BIC", "swinir-vit": "S", "ds": "DS", "par": "PAR",
              "ser": "SER", "dts-adapted": "DTS_ADAPTED", "bacrs": "FULL", "bicubic-bacrs": "FULL",
              "clark": "CLARK", "focal-ds": "FOCAL_DS", "frozen-bacrs": "FULL"}


BICUBIC = {"bicubic-vit", "bicubic-bacrs"}


NEEDS_OOF = {"par", "bacrs", "bicubic-bacrs", "clark", "frozen-bacrs"}


FACTORY = "bacrs_model:build"


def main_method(method):
    return "bicubic-vit" if method in BICUBIC else "swinir-vit"


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise ValueError("Expected a positive integer")
    return number


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose a CPU or CUDA device")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def model_provider(spec, config_path, middle_depth=6):
    module, colon, name = spec.partition(":")
    if not colon or not module or not name:
        raise ValueError("Use an importable model factory in the form module:callable")
    factory = getattr(importlib.import_module(module), name)
    options = {}
    if spec == FACTORY and config_path is None:
        config_path = Path(__file__).with_name("initialization.json")
        if not config_path.is_file():
            config_path = None
    if config_path:
        options = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if not isinstance(options, dict):
            raise ValueError("Model configuration must be a JSON object")

    def build(method, seed, stage):
        seed_everything(seed)
        config = dict(options, method=method, condition=METHOD_CODES[method], middle_depth=middle_depth,
                      arm="BIC" if method in BICUBIC else "SR", stage=stage,
                      seed=seed, initialization_seed=seed)
        model = factory(config)
        if not isinstance(model, torch.nn.Module):
            raise TypeError("The model factory must return a torch.nn.Module")
        return model

    return build


def cache_row_keys(rows):
    return [(r.name, str(r.index), str(r.label), str(r.fold), r.group) for r in rows]


def load_evaluator(args, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    dataset = args.dataset or checkpoint.get("dataset")
    if args.dataset and checkpoint.get("dataset", dataset) != dataset:
        raise ValueError("Dataset and checkpoint disagree")
    recorded = tuple(checkpoint.get("classes", DATASET_CLASSES.get(dataset, ())))
    if len(recorded) != 5 or set(recorded) != set(REPORT_CLASSES):
        raise ValueError("Use --dataset to specify the logit order of an external checkpoint")
    if dataset and DATASET_CLASSES[dataset] != recorded:
        raise ValueError("Checkpoint class order does not match the dataset")
    weights = checkpoint["model"]
    frontend = args.frontend or checkpoint.get("frontend")
    if frontend is None:
        frontend = "swinir-vit" if any(k.startswith("sr.") for k in weights) else "bicubic-vit"
    seed = args.seed if args.seed is not None else checkpoint.get("seed", 42)
    model = model_provider(args.factory, args.model_config)(frontend, seed, "test")
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), [recorded.index(label) for label in REPORT_CLASSES]


@contextmanager
def atomic_file(destination, *, binary=False):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    options = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".writing-", delete=False, **options) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def class_weights(labels, device):
    counts = torch.bincount(torch.as_tensor(labels), minlength=len(CLASSES))
    if (counts == 0).any():
        raise ValueError("The training split must contain all five classes")
    weights = counts.double().rsqrt()
    return (weights / weights.mean()).to(device)


def centered_bias(logits, epsilon=0.1):
    raw = logits.detach().float()
    if epsilon == 0:
        log_prior = raw.log_softmax(-1)
    else:
        log_prior = ((1 - epsilon) * raw.softmax(-1) + epsilon / len(CLASSES)).log()
    return log_prior - log_prior.mean(-1, keepdim=True)


def residual_scores(method, a, b, bias):
    if method in {"ds", "focal-ds"}:
        return a, b
    if method == "ser":
        return a, a.detach() + b
    first = bias + a
    second = bias + b if method == "par" else first.detach() + b
    return first, second


def weighted_ce(logits, labels, weights, denominator):
    return F.cross_entropy(logits.double(), labels, weight=weights, reduction="sum") / denominator


def focal(logits, labels, weights, denominator):
    log_pt = logits.double().log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
    return (-(1 - log_pt.exp()).square() * log_pt * weights[labels]).sum() / denominator


def training_loss(method, output, reference, labels, weights, denominator, batch_size,
                  update, steps_per_epoch, total_updates, bias=None, lambda_max=0.1):
    criterion = focal if method == "focal-ds" else weighted_ce
    scores = output["logits"]
    if method == "clark":
        scores = scores + bias.detach()
    loss = criterion(scores, labels, weights, denominator)
    if method not in BICUBIC:
        reconstructed = output["sr"]
        if reconstructed.shape != reference.shape:
            raise ValueError("The SR output must have shape [batch, 3, 224, 224]")
        error = (reconstructed.float() - reference).abs().flatten(1).mean(1)
        loss = loss + error.sum() / batch_size
    if method in RESIDUAL:
        a, b = residual_scores(method, output["rA"], output["rB"], bias)
        ramp = lambda_max * min((update + 1) / (3 * steps_per_epoch), 1.0)
        loss = loss + ramp * (criterion(a, labels, weights, denominator)
                              + criterion(b, labels, weights, denominator))
    if method == "dts-adapted":
        logits = output["dts_logits"]
        if logits.shape != (12, len(labels), len(CLASSES)):
            raise ValueError("dts_logits must have shape [12, batch, 5]")
        depth = torch.arange(1, 13, device=labels.device, dtype=torch.float32) / 12
        gap = 10 * torch.expm1(0.5 * depth) / math.expm1(0.5)
        targets = (gap[:, None, None] * F.one_hot(labels, len(CLASSES)).float()[None]).softmax(-1)
        per_example = -(targets.double() * logits.double().log_softmax(-1)).sum(-1)
        depth_loss = (per_example * weights[labels][None]).sum(-1).mean() / denominator
        loss = loss + 0.5 * (1 - update / total_updates) * depth_loss
    return loss


def make_optimizer(model, device):
    groups = {"sr": [], "vit": [], "classifier": [], "aux_heads": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            module = name.split(".", 1)[0]
            groups[module if module in groups else "classifier"].append(parameter)
    rates = {"sr": 1e-5, "vit": 2e-5, "classifier": 1e-3, "aux_heads": 1e-3}
    params = [{"params": values, "lr": rates[key], "initial_lr": rates[key]}
              for key, values in groups.items() if values]
    return torch.optim.AdamW(params, weight_decay=0.05, betas=(0.9, 0.999),
                             eps=1e-8, fused=(device.type == "cuda"))


def epoch_factor(epoch, epochs):
    warmup = min(3, epochs)
    if epoch < warmup:
        return (epoch + 1) / warmup
    phase = (epoch - warmup + 1) / (epochs - warmup)
    return 0.1 + 0.9 * (1 + math.cos(math.pi * phase)) / 2


def clock_factor(epoch, elapsed, warmup_end, budget):
    if epoch < 3:
        return (epoch + 1) / 3
    phase = min(1.0, max(0.0, (elapsed - warmup_end) / (budget - warmup_end)))
    return 0.1 + 0.9 * (1 + math.cos(math.pi * phase)) / 2


def optimization_step(model, optimizer, method, rows, images, batch, weights, cache,
                      args, device, epoch, update, steps):
    labels = torch.tensor([rows[i].label for i in batch], device=device)
    denominator = weights[labels].sum()
    use_aux = method in RESIDUAL or method == "dts-adapted"
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(batch), args.microbatch):
        part = batch[start:start + args.microbatch]
        codes, domains = zip(*(training_view(args.seed, epoch, rows[i].index) for i in part))
        reference = references((images[i] for i in part), codes, device)
        low = low_resolution(reference)
        if any(domains):
            mask = torch.tensor(domains, device=device, dtype=torch.bool)
            low[mask] = blur(low[mask])
        bias = None
        if cache is not None:
            raw = cache[part, list(codes), list(domains)]
            bias = centered_bias(torch.from_numpy(raw).to(device), args.epsilon)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            output = model(low, auxiliary=True) if use_aux else model(low)
        if output["logits"].shape != (len(part), len(CLASSES)):
            raise ValueError("logits must have shape [batch, 5]")
        value = training_loss(method, output, reference, labels[start:start + len(part)], weights,
                              denominator, len(batch), update, steps, args.epochs * steps, bias,
                              args.lambda_max)
        if not torch.isfinite(value):
            raise FloatingPointError("Nonfinite training loss")
        value.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


@torch.inference_mode()
def validation_status(model, rows, weights, device):
    original_mode = model.training
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        try:
            model.eval()
            scores = predict(model, rows, 8, device)
            y = torch.tensor([row.label for row in rows], device=device)
            result = {}
            for i, condition in enumerate(CONDITIONS):
                logits = torch.from_numpy(scores[:, i]).to(device)
                result[condition] = {
                    "n": len(rows),
                    "accuracy_pct": 100 * int((logits.argmax(-1) == y).sum()) / len(rows),
                    "weighted_ce": float(weighted_ce(logits, y, weights, weights[y].sum())),
                }
            return result
        finally:
            model.train(original_mode)


def fit(build, method, indices, rows, images, args, device, cache=None, budget=None, validation=None):
    model = build(method, args.seed, "train").to(device).train()
    optimizer = make_optimizer(model, device)
    weights = class_weights([rows[i].label for i in indices], device)
    steps = math.ceil(len(indices) / args.batch_size)
    seed_everything(args.seed + 10000)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.monotonic()
    warmup_end = None
    update = completed_epochs = 0
    elapsed = 0.0
    stopped = False
    validation_history = {}
    while not stopped and (budget is not None or completed_epochs < args.epochs):
        epoch = completed_epochs
        rng = torch.Generator().manual_seed(args.seed + epoch * 100003)
        order = [indices[i] for i in torch.randperm(len(indices), generator=rng).tolist()]
        for offset in range(0, len(order), args.batch_size):
            if budget is None:
                factor = epoch_factor(epoch, args.epochs)
            else:
                factor = clock_factor(epoch, time.monotonic() - started, warmup_end, budget)
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * factor
            batch = order[offset:offset + args.batch_size]
            optimization_step(model, optimizer, method, rows, images, batch, weights, cache,
                              args, device, epoch, update, steps)
            update += 1
            if budget is not None and device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.monotonic() - started
            if update == 3 * steps:
                warmup_end = elapsed
            if offset + len(batch) == len(order):
                completed_epochs = epoch + 1
            if budget is not None and elapsed >= budget:
                stopped = True
                break
        if validation and completed_epochs == epoch + 1 and completed_epochs in (1, 8, 16, 30) and not stopped:
            validation_history[completed_epochs] = validation_status(model, validation, weights, device)
            print(json.dumps({"epoch": completed_epochs, "validation": validation_history[completed_epochs]}))
        print(f"{method}  epoch={epoch + 1}  updates={update}  seconds={elapsed:.1f}", flush=True)
    return model, {"full_epochs": completed_epochs, "updates": update, "training_seconds": elapsed,
                   "validation": validation_history}


@torch.inference_mode()
def score_fold(model, held, images, logits, device, batch_size):
    model.eval()
    for start in range(0, len(held), batch_size):
        part = held[start:start + batch_size]
        for code in range(8):
            reference = references((images[i] for i in part), [code] * len(part), device)
            clean = low_resolution(reference)
            for domain, low in enumerate((clean, blur(clean))):
                values = model(low)["logits"].float().cpu().numpy()
                if values.shape != (len(part), len(CLASSES)) or not np.isfinite(values).all():
                    raise ValueError("Expected five finite reference logits for every crop")
                logits[part, code, domain] = values


def build_oof(build, rows, images, args, device, row_keys):
    folds = reference_folds(rows, args.fold_seed)
    logits = np.full((len(rows), 8, 2, len(CLASSES)), np.nan, dtype=np.float32)
    for fold in range(3):
        train = np.flatnonzero(folds != fold).tolist()
        held = np.flatnonzero(folds == fold).tolist()
        print(f"Reference fold {fold + 1}/3", flush=True)
        model, _ = fit(build, "bicubic-vit", train, rows, images, args, device)
        score_fold(model, held, images, logits, device, args.cache_batch)
        del model
    with atomic_file(args.output, binary=True) as stream:
        np.savez(stream, logits=logits, fold=folds, seed=args.seed, classes=args.classes,
                 row_keys=np.asarray(row_keys, dtype=str), reference_epochs=args.epochs)


def read_oof(path, count, seed, row_keys, classes=CLASSES):
    with np.load(path, allow_pickle=False) as contents:
        if (int(contents["seed"]) != seed or not np.array_equal(contents["row_keys"], np.asarray(row_keys, dtype=str))
                or tuple(contents["classes"].tolist()) != classes):
            raise ValueError("The OOF cache must match the training CSV, seed and class order")
        scores = contents["logits"]
    if scores.shape != (count, 8, 2, len(CLASSES)) or scores.dtype != np.float32 or not np.isfinite(scores).all():
        raise ValueError("Invalid OOF logits")
    return scores


def anonymous_id(dataset, digest, name=""):
    return hashlib.sha256(f"{dataset}\0{name}\0{digest}".encode("utf-8")).hexdigest()[:32]


def identify(path, dataset):
    if dataset == "inhouse":
        with Image.open(path) as raw:
            pixels = raw.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC).tobytes()
        return anonymous_id(dataset, hashlib.sha256(pixels).hexdigest())
    return anonymous_id(dataset, hashlib.sha256(path.read_bytes()).hexdigest(), path.name)


def bind(rows, dataset, images):
    if images.is_file() and images.suffix.lower() == ".npy" and dataset == "inhouse":
        bank = np.load(images, mmap_mode="r", allow_pickle=False)
        if bank.ndim != 4 or bank.shape[1:] != (224, 224, 3) or bank.dtype != np.uint8:
            raise ValueError("Expected an RGB uint8 bank with shape [N,224,224,3]")
        for row in rows:
            rgb = bank[int(row["cache_index"])]
            if anonymous_id(dataset, hashlib.sha256(rgb.tobytes()).hexdigest()) != row["id"]:
                raise ValueError(f"Reference bank mismatch for {row['id']}")
        return {r["id"]: images for r in rows}
    if not images.is_dir():
        raise ValueError("Supply an image directory or a controlled in-house reference bank")
    wanted = {r["id"] for r in rows}
    found = {}
    for path in sorted(images.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"} or not path.is_file():
            continue
        key = path.stem if path.stem in wanted else identify(path, dataset)
        if key in wanted:
            found.setdefault(key, path)
    missing = wanted.difference(found)
    if missing:
        raise ValueError(f"{len(missing)} unmatched IDs, first: {min(missing)}")
    return found


def bind_main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATASET_CLASSES), required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    with args.split_file.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    parts = {"inhouse": ("train", "dev"), "raabin": ("train", "Test-A"), "pbc": ("train", "val", "test")}
    splits = parts[args.dataset]
    if {r["split"] for r in rows} != set(splits):
        parser.error("Unexpected split names for the selected dataset")
    for row in rows:
        if row["label"] not in DATASET_CLASSES[args.dataset] or int(row["cache_index"]) < 0:
            parser.error("Unexpected class or cache index")
        if row["split"] == "train" and row["fold"] not in {"0", "1", "2"}:
            parser.error("Training rows require a reference fold")
    matched = bind(rows, args.dataset, args.images.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    for split in splits:
        dest = args.out / (split + ".csv")
        if dest.resolve() == args.split_file.resolve():
            parser.error("Choose an output directory separate from the source split file")
        with atomic_file(dest) as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "id", "label", "fold", "cache_index", "group"])
            for row in rows:
                if row["split"] == split:
                    path = Path(os.path.relpath(matched[row["id"]], args.out.resolve())).as_posix()
                    writer.writerow([path, row["id"], row["label"], row["fold"], row["cache_index"], row["group"]])
        print(dest.name, sum(r["split"] == split for r in rows))


def train_main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--train", type=Path, required=True, help="Training CSV")
    common.add_argument("--factory", default=FACTORY, help="Model factory, module:callable")
    common.add_argument("--dataset", choices=tuple(DATASET_CLASSES), required=True)
    common.set_defaults(epsilon=0.1, lambda_max=0.1, middle_depth=6)
    common.add_argument("--model-config", type=Path, help="JSON settings for the factory")
    common.add_argument("--output", type=Path, required=True)
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--epochs", type=positive_integer, default=30)
    common.add_argument("--batch-size", type=positive_integer, default=32, help="Effective batch size")
    common.add_argument("--microbatch", type=positive_integer, default=16)
    common.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    commands = parser.add_subparsers(dest="command", required=True)
    references = commands.add_parser("oof", parents=[common], help="Fit three bicubic references")
    references.add_argument("--fold-seed", type=int)
    references.add_argument("--cache-batch", type=positive_integer, default=1)
    student = commands.add_parser("fit", parents=[common], help="Train the selected method")
    student.add_argument("--method", choices=sorted(METHOD_CODES), default="bacrs")
    student.add_argument("--oof-cache", type=Path)
    student.add_argument("--val", type=Path, help="PBC monitoring split, default val.csv beside train.csv")
    student.add_argument("--epsilon", type=float, default=0.1)
    student.add_argument("--middle-depth", type=int, default=6, choices=(0, 3, 6, 9))
    student.add_argument("--lambda-max", type=float, default=0.1)
    student.add_argument("--time-budget", type=float, metavar="SECONDS", help="Wall-time budget for swinir-vit")
    args = parser.parse_args(argv)
    args.classes = DATASET_CLASSES[args.dataset]
    if args.command == "oof" and args.fold_seed is None:
        args.fold_seed = 20261110 if args.dataset == "pbc" else 20261107
    inputs = [args.train, args.model_config]
    validation = None
    if args.command == "fit":
        if args.val and args.dataset != "pbc":
            parser.error("--val is a PBC-only monitoring option")
        if args.dataset == "pbc":
            default_val = args.train.with_name("val.csv")
            if args.val is None and default_val.is_file():
                args.val = default_val
            if args.val:
                if args.val.resolve() == args.train.resolve():
                    parser.error("Choose distinct training and validation CSV files")
                validation = read_manifest(args.val, args.classes)
                inputs.append(args.val)
        if (args.method in NEEDS_OOF) != bool(args.oof_cache):
            parser.error("Supply --oof-cache exactly for " + ", ".join(sorted(NEEDS_OOF)))
        if not 0 <= args.epsilon <= 1 or not math.isfinite(args.lambda_max) or args.lambda_max < 0:
            parser.error("Use epsilon in [0,1] and a finite nonnegative lambda-max")
        if args.method != "bacrs" and (args.epsilon, args.middle_depth, args.lambda_max) != (0.1, 6, 0.1):
            parser.error("Sensitivity options apply to --method bacrs")
        if args.time_budget is not None and (args.method != "swinir-vit"
                or not math.isfinite(args.time_budget) or args.time_budget <= 0):
            parser.error("--time-budget requires swinir-vit and a positive number of seconds")
        inputs.append(args.oof_cache)
    if any(path and path.resolve() == args.output.resolve() for path in inputs):
        parser.error("Choose an output path separate from the inputs")
    rows = read_manifest(args.train, args.classes)
    row_keys = cache_row_keys(rows)
    build = model_provider(args.factory, args.model_config, args.middle_depth)
    device = device_for(args.device)
    cache = None
    if args.command == "fit" and args.oof_cache:
        cache = read_oof(args.oof_cache, len(rows), args.seed, row_keys, args.classes)
    images = [read_rgb(row) for row in rows]
    if args.command == "oof":
        build_oof(build, rows, images, args, device, row_keys)
    else:
        model, stats = fit(build, args.method, range(len(rows)), rows, images, args,
                           device, cache, args.time_budget, validation)
        weights = {key: value.detach().cpu() for key, value in model.state_dict().items()
                   if not key.startswith("aux_heads.")}
        with atomic_file(args.output, binary=True) as stream:
            torch.save({"model": weights, "method": args.method, "frontend": main_method(args.method),
                        "classes": list(args.classes), "seed": args.seed, "dataset": args.dataset,
                        "epsilon": args.epsilon, "lambda_max": args.lambda_max,
                        "middle_depth": args.middle_depth, **stats}, stream)
    print(args.output.name)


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
    return {
        "accuracy": float(tp.sum() / counts.sum()), "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "matrix_classes": list(REPORT_CLASSES), "confusion_true_by_pred": counts.tolist(),
        "per_class": {name: {"support": int(support[i]), "precision": float(precision[i]),
                             "recall": float(recall[i]), "f1": float(f1[i])}
                      for i, name in enumerate(REPORT_CLASSES)},
    }


def test_main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True, help="Evaluation CSV")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--factory", default=FACTORY)
    parser.add_argument("--dataset", choices=tuple(DATASET_CLASSES))
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--frontend", choices=("swinir-vit", "bicubic-vit"), help="Frontend for an external checkpoint")
    parser.add_argument("--seed", type=int, help="Initialization seed for an external checkpoint")
    parser.add_argument("--batch-size", type=positive_integer, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--metrics", type=Path, help="Write metrics as JSON")
    parser.add_argument("--predictions", type=Path, help="Write per-crop probabilities as CSV")
    args = parser.parse_args(argv)
    inputs = {p.resolve() for p in (args.test, args.checkpoint, args.model_config) if p}
    outputs = [p.resolve() for p in (args.predictions, args.metrics) if p]
    if len(outputs) != len(set(outputs)) or inputs.intersection(outputs):
        parser.error("Choose distinct input and output paths")
    rows = read_manifest(args.test, REPORT_CLASSES)
    device = device_for(args.device)
    model, order = load_evaluator(args, device)
    logits = predict(model, rows, args.batch_size, device)[:, :, order]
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
        with atomic_file(args.predictions) as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "condition", "true", "predicted", *[f"p_{c}" for c in REPORT_CLASSES]])
            for i, row in enumerate(rows):
                for d, name in enumerate(CONDITIONS):
                    writer.writerow([row.name, name, REPORT_CLASSES[row.label], REPORT_CLASSES[predicted[i, d]],
                                     *probabilities[i, d].tolist()])
        print(args.predictions.name)


@torch.inference_mode()
def infer_main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", choices=("crop", "lr56"), default="crop")
    parser.add_argument("--blur", action="store_true", help="Apply Gaussian blur on the 56-pixel grid")
    parser.add_argument("--dataset", choices=tuple(DATASET_CLASSES))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--factory", default=FACTORY)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--frontend", choices=("swinir-vit", "bicubic-vit"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    device = device_for(args.device)
    model, order = load_evaluator(args, device)
    with Image.open(args.image) as raw:
        image = raw.convert("RGB")
        if args.input == "crop":
            image = image.resize((224, 224), Image.Resampling.BICUBIC)
        elif image.size != (56, 56):
            parser.error("--input lr56 requires a 56 x 56 image")
        rgb = references([np.asarray(image)], [0], device)
    low = low_resolution(rgb) if args.input == "crop" else rgb
    logits = model(blur(low) if args.blur else low)["logits"][0, order].float()
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite classifier output")
    print(json.dumps({"prediction": REPORT_CLASSES[logits.argmax().item()],
                      "probabilities": dict(zip(REPORT_CLASSES, logits.softmax(-1).tolist()))}, indent=2))


def main():
    args = sys.argv[1:]
    commands = {"bind": bind_main, "test": test_main, "infer": infer_main}
    if args and args[0] in {"oof", "fit"}:
        train_main(args)
    elif args and args[0] in commands:
        commands[args[0]](args[1:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("command", choices=["bind", "oof", "fit", "test", "infer"])
        parser.parse_args(args)


if __name__ == "__main__":
    main()
