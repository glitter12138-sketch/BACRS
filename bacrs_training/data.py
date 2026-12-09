"""Cell crops, paired image conditions, and grouped reference folds."""

import csv
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


CLASSES = ("NEU", "LYM", "BAS", "MON", "EOS")
REPORT_CLASSES = ("NEU", "LYM", "MON", "EOS", "BAS")
CONDITIONS = ("clean", "blur")


@dataclass(frozen=True)
class Crop:
    path: Path
    label: int
    name: str
    group: str
    index: int
    fold: int | None


def read_manifest(path):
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
                label = CLASSES.index(row["label"].strip().upper())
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
