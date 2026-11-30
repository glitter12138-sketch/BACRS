"""Effective-batch objectives for BACRS and its training comparators."""

import math

import torch
from torch.nn import functional as F

from .data import CLASSES
from .runtime import BICUBIC, RESIDUAL


def class_weights(labels, device):
    counts = torch.bincount(torch.as_tensor(labels), minlength=len(CLASSES))
    if (counts == 0).any():
        raise ValueError("The training split must contain all five classes")
    weights = counts.double().rsqrt()
    return (weights / weights.mean()).to(device)


def centered_bias(logits):
    probabilities = logits.detach().float().softmax(-1)
    log_prior = (0.9 * probabilities + 0.1 / len(CLASSES)).log()
    return log_prior - log_prior.mean(-1, keepdim=True)


def residual_scores(method, a, b, bias):
    if method == "ds":
        return a, b
    if method == "ser":
        return a, a.detach() + b
    first = bias + a
    second = bias + b if method == "par" else first.detach() + b
    return first, second


def weighted_ce(logits, labels, weights, denominator):
    return F.cross_entropy(logits.double(), labels, weight=weights, reduction="sum") / denominator


def training_loss(method, output, reference, labels, weights, denominator, batch_size,
                  update, steps_per_epoch, total_updates, bias=None):
    loss = weighted_ce(output["logits"], labels, weights, denominator)
    if method not in BICUBIC:
        reconstructed = output["sr"]
        if reconstructed.shape != reference.shape:
            raise ValueError("The SR output must have shape [batch, 3, 224, 224]")
        error = (reconstructed.float() - reference).abs().flatten(1).mean(1)
        loss = loss + error.sum() / batch_size
    if method in RESIDUAL:
        a, b = residual_scores(method, output["rA"], output["rB"], bias)
        ramp = 0.1 * min((update + 1) / (3 * steps_per_epoch), 1.0)
        loss = loss + ramp * (weighted_ce(a, labels, weights, denominator)
                              + weighted_ce(b, labels, weights, denominator))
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
