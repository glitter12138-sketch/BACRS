"""Model fitting and three-fold reference scoring."""

import math
import time

import numpy as np
import torch

from .data import CLASSES, blur, low_resolution, reference_folds, references, training_view
from .objective import centered_bias, class_weights, training_loss
from .runtime import RESIDUAL, atomic_file, seed_everything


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
            bias = centered_bias(torch.from_numpy(raw).to(device))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            output = model(low, auxiliary=True) if use_aux else model(low)
        if output["logits"].shape != (len(part), len(CLASSES)):
            raise ValueError("logits must have shape [batch, 5]")
        value = training_loss(method, output, reference, labels[start:start + len(part)], weights,
                              denominator, len(batch), update, steps, args.epochs * steps, bias)
        if not torch.isfinite(value):
            raise FloatingPointError("Nonfinite training loss")
        value.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def fit(build, method, indices, rows, images, args, device, cache=None, budget=None):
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
        print(f"{method}  epoch={epoch + 1}  updates={update}  seconds={elapsed:.1f}", flush=True)
    return model, {"full_epochs": completed_epochs, "updates": update, "training_seconds": elapsed}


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
        np.savez(stream, logits=logits, fold=folds, seed=args.seed, classes=CLASSES,
                 row_keys=np.asarray(row_keys, dtype=str), reference_epochs=args.epochs)


def read_oof(path, count, seed, row_keys):
    with np.load(path, allow_pickle=False) as contents:
        if (int(contents["seed"]) != seed or not np.array_equal(contents["row_keys"], np.asarray(row_keys, dtype=str))
                or tuple(contents["classes"].tolist()) != CLASSES):
            raise ValueError("The OOF cache must match the training CSV, seed and class order")
        scores = contents["logits"]
    if scores.shape != (count, 8, 2, len(CLASSES)) or scores.dtype != np.float32 or not np.isfinite(scores).all():
        raise ValueError("Invalid OOF logits")
    return scores
