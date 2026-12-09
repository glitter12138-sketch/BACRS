"""SwinIR/FlexiViT classifier and training-only readouts from the study models."""

from functools import partial
from math import isqrt
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from timm.layers import resample_abs_pos_embed, trunc_normal_
from timm.layers.format import Format
from torch import nn
from torch.nn import functional as F

from network_swinir import SwinIR

RESIDUAL = {"ds", "par", "ser", "bacrs", "bicubic-bacrs", "focal-ds", "frozen-bacrs"}


def _load_vit(vit, weights_path):
    weights = {k: v for k, v in load_file(str(weights_path)).items() if not k.startswith("head.")}
    side = isqrt(weights["pos_embed"].shape[1])
    weights["pos_embed"] = resample_abs_pos_embed(
        weights["pos_embed"], [14, 14], old_size=(side, side), num_prefix_tokens=0
    )
    vit.load_state_dict(weights, strict=True)


class Classifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.method = config["method"]
        self.depth = config.get("middle_depth", 6)
        self.frozen = self.method == "frozen-bacrs"
        initialization = config["initialization_seed"]
        training = config["stage"] == "train"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(initialization)
            self.vit = timm.create_model(
                "flexivit_small.600ep_in1k", pretrained=False, num_classes=0,
                img_size=224, drop_rate=0.0, drop_path_rate=0.0,
            )
            if training:
                _load_vit(self.vit, Path(config["vit_weights"]))
            self.classifier = nn.Linear(384, 5)
        for block in self.vit.blocks:
            block.attn.fused_attn = False
        self.vit.dynamic_img_size = True
        self.vit.patch_embed.strict_img_size = False
        self.vit.patch_embed.flatten = False
        self.vit.patch_embed.output_fmt = Format.NHWC
        self.vit.patch_embed.dynamic_img_pad = False
        self.sr = None
        if config["arm"] == "SR":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(initialization)
                self.sr = SwinIR(
                    upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1.0,
                    depths=[6] * 4, embed_dim=60, num_heads=[6] * 4, mlp_ratio=2,
                    upsampler="pixelshuffledirect", resi_connection="1conv",
                )
            if training:
                state = torch.load(config["sr_weights"], map_location="cpu", weights_only=True)
                self.sr.load_state_dict(state.get("params_ema", state.get("params", state)), strict=True)
            if self.frozen:
                self.sr.requires_grad_(False)
                self.sr.eval()
        if self.method in RESIDUAL or self.method == "dts-adapted":
            self._init_readouts(config.get("module_seed", 20261106))

    def _init_readouts(self, module_seed):
        dts = self.method == "dts-adapted"
        names = [str(i) for i in range(11)] if dts else ["A", "B"]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(module_seed)
            self.aux_heads = nn.ModuleDict({
                name: nn.Sequential(nn.LayerNorm(384, eps=1e-6 if dts else 1e-5), nn.Linear(384, 5))
                for name in names
            })
            for head in self.aux_heads.values():
                if dts:
                    trunc_normal_(head[1].weight, std=0.02)
                else:
                    nn.init.zeros_(head[1].weight)
                nn.init.zeros_(head[1].bias)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.sr.eval()
        return self

    def _readout_hooks(self, taps):
        def capture(key, module, inputs, output):
            taps[key] = output

        def entrance_cls(module, inputs):
            taps["B"] = inputs[0]

        if self.method == "dts-adapted":
            return [self.vit.blocks[i].register_forward_hook(partial(capture, str(i))) for i in range(11)]
        if self.method not in RESIDUAL:
            return []
        if self.depth == 0:
            middle = self.vit.blocks[0].register_forward_pre_hook(entrance_cls)
        else:
            middle = self.vit.blocks[self.depth - 1].register_forward_hook(partial(capture, "B"))
        return [self.vit.patch_embed.register_forward_hook(partial(capture, "A")), middle]

    def forward(self, low, auxiliary=False):
        if self.sr is None:
            with torch.autocast(low.device.type, enabled=False):
                image = F.interpolate(low.float(), (224, 224), mode="bicubic",
                                      align_corners=False, antialias=False).clamp(0, 1)
        else:
            image = self.sr(low)
        taps = {}
        handles = self._readout_hooks(taps) if auxiliary else []
        try:
            tokens = self.vit.forward_features(image * 2 - 1)
            cls = self.vit.forward_head(tokens, pre_logits=True)
            out = {"logits": self.classifier(cls).float(), "sr": image}
        finally:
            for handle in handles:
                handle.remove()
        if taps:
            with torch.autocast(low.device.type, enabled=False):
                if self.method == "dts-adapted":
                    scores = [head(taps[k][:, 0].float()) for k, head in self.aux_heads.items()]
                    out["dts_logits"] = torch.stack([*scores, out["logits"]])
                else:
                    out["rA"] = self.aux_heads["A"](taps["A"].float().mean((1, 2)))
                    out["rB"] = self.aux_heads["B"](taps["B"][:, 0].float())
        return out


def build(config):
    options = dict(config)
    options.setdefault("method", "bacrs")
    options.setdefault("stage", "train")
    options.setdefault("initialization_seed", options.get("seed", 42))
    options.setdefault("arm", "BIC" if options["method"] in {"bicubic-vit", "bicubic-bacrs"} else "SR")
    options.setdefault("vit_weights", "weights/FlexiViT-small.safetensors")
    options.setdefault("sr_weights", "weights/SwinIR-S_x4.pth")
    options.setdefault("middle_depth", 6)
    return Classifier(options)
