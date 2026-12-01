#!/usr/bin/env python3
"""Differentiable GFPGAN crop refiner (aligned face, no face detector)."""

from __future__ import annotations

import os
import os.path as osp
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_GFPGAN_ROOT = os.environ.get('GFPGAN_ROOT', '/mnt/data/wy_projects/GFPGAN-master')
DEFAULT_GFPGAN_CKPT = os.environ.get(
    'GFPGAN_CKPT',
    osp.join(DEFAULT_GFPGAN_ROOT, 'experiments/pretrained_models/GFPGANv1.4.pth'),
)


def _ensure_gfpgan_path(gfpgan_root):
    root = osp.abspath(gfpgan_root)
    if root not in sys.path:
        sys.path.insert(0, root)


class GfpGanRefiner(nn.Module):
    """Refine [0,1] BCHW face crops via frozen GFPGANv1.4 (512 internal resolution)."""

    def __init__(
        self,
        model_path=None,
        gfpgan_root=None,
        out_size=512,
        device=None,
        blend_weight=1.0,
    ):
        super().__init__()
        _ensure_gfpgan_path(gfpgan_root or DEFAULT_GFPGAN_ROOT)
        from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean

        model_path = model_path or DEFAULT_GFPGAN_CKPT
        if not osp.isfile(model_path):
            raise FileNotFoundError('GFPGAN weight not found: %s' % model_path)

        self.out_size = int(out_size)
        self.blend_weight = float(blend_weight)
        self.gfpgan = GFPGANv1Clean(
            out_size=self.out_size,
            num_style_feat=512,
            channel_multiplier=2,
            decoder_load_path=None,
            fix_decoder=False,
            num_mlp=8,
            input_is_latent=True,
            different_w=True,
            narrow=1,
            sft_half=True,
        )
        ckpt = torch.load(model_path, map_location='cpu')
        key = 'params_ema' if 'params_ema' in ckpt else 'params'
        self.gfpgan.load_state_dict(ckpt[key], strict=True)
        self.gfpgan.eval()
        for p in self.gfpgan.parameters():
            p.requires_grad = False

        if device is not None:
            self.to(device)

    def _to_gfpgan_input(self, img_att):
        """[0,1] BCHW → [-1,1] BCHW @ out_size."""
        if img_att.shape[-1] != self.out_size:
            x = F.interpolate(
                img_att, size=(self.out_size, self.out_size),
                mode='bilinear', align_corners=False)
        else:
            x = img_att
        return x * 2.0 - 1.0

    def _from_gfpgan_output(self, out, size):
        """[-1,1] BCHW → [0,1] BCHW @ size."""
        img = (out + 1.0) * 0.5
        if size != self.out_size:
            img = F.interpolate(img, size=(size, size), mode='bilinear', align_corners=False)
        return img.clamp(0.0, 1.0)

    def forward(self, img_att, randomize_noise=False):
        """img_att: (B,3,H,W) in [0,1]. Returns refined tensor same shape."""
        h, w = img_att.shape[-2:]
        x_in = img_att
        x = self._to_gfpgan_input(img_att)
        out, _ = self.gfpgan(x, return_rgb=False, randomize_noise=randomize_noise)
        refined = self._from_gfpgan_output(out, h)
        if self.blend_weight >= 1.0:
            return refined
        if self.blend_weight <= 0.0:
            return x_in
        return (self.blend_weight * refined + (1.0 - self.blend_weight) * x_in).clamp(0.0, 1.0)

    @torch.no_grad()
    def refine_bgr(self, crop_bgr):
        """BGR uint8 crop → refined BGR uint8 (inference helper)."""
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        dev = next(self.parameters()).device
        t = t.to(dev)
        out = self.forward(t, randomize_noise=False)
        out = (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
