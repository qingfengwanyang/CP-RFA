#!/usr/bin/env python3
"""Recovery Refinement Module：在 SimSwap 身份恢复基础上精修像素。"""

import torch
import torch.nn as nn


class RecoveryRefinementModule(nn.Module):
    """rec = rec0 + delta(anon, rec0, z_orig)，零初始化最后一层。"""

    def __init__(self, identity_dim=512, ngf=32):
        super().__init__()
        self.id_fc = nn.Sequential(
            nn.Linear(identity_dim, ngf),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.net = nn.Sequential(
            nn.Conv2d(6 + ngf, ngf, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ngf, ngf, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ngf, ngf, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ngf, 3, 3, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, anon, rec0, z_orig):
        """
        anon, rec0: (B,3,H,W) in [0,1]
        z_orig: (B,512) L2-normalized
        """
        if z_orig.dim() == 1:
            z_orig = z_orig.unsqueeze(0)
        B, _, H, W = anon.shape
        id_sp = self.id_fc(z_orig).view(B, -1, 1, 1).expand(-1, -1, H, W)
        delta = self.net(torch.cat([anon, rec0, id_sp], dim=1))
        return (rec0 + delta).clamp(0.0, 1.0)


class RecoveryRefinementModuleV3(RecoveryRefinementModule):
    """v3：门控残差 — rec0 已好时减小 delta，避免帮倒忙。"""

    def forward(self, anon, rec0, z_orig, id_rec0=None, gate_thresh=0.88, gate_k=30.0):
        if z_orig.dim() == 1:
            z_orig = z_orig.unsqueeze(0)
        B, _, H, W = anon.shape
        id_sp = self.id_fc(z_orig).view(B, -1, 1, 1).expand(-1, -1, H, W)
        delta = self.net(torch.cat([anon, rec0, id_sp], dim=1))
        if id_rec0 is None:
            alpha = 1.0
        else:
            if not torch.is_tensor(id_rec0):
                id_rec0 = torch.tensor([id_rec0], device=anon.device, dtype=anon.dtype)
            if id_rec0.dim() == 0:
                id_rec0 = id_rec0.unsqueeze(0)
            alpha = torch.sigmoid(gate_k * (gate_thresh - id_rec0)).view(-1, 1, 1, 1)
        return (rec0 + alpha * delta).clamp(0.0, 1.0)
