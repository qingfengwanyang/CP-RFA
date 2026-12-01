#!/usr/bin/env python3
"""
Pix2Pix U-Net + CDMM 密码条件化人脸匿名化生成器

核心设计：
1. 标准 Pix2Pix U-Net 编码器-解码器（8层下采样/上采样 + Skip 连接）
2. CDMM 插件：ChaosModifier 直接插入，输出 AdaIN 参数调制解码器每层
3. Skip 连接保障人脸结构完整性（解决 V12 无 Skip 导致的五官扭曲）
4. AdaIN 替代 InstanceNorm，密码信号贯穿解码器全程

参数量：~54M (生成器 ~54M + 判别器 ~2.8M)
"""

import torch  
import torch.nn as nn
import torch.nn.functional as F


def registration_password(batch_size, password_dim, device):
    """方案A：全局注册密码 p* = one-hot（第0维为1）"""
    p = torch.zeros(batch_size, password_dim, device=device)
    p[:, 0] = 1.0
    return p


def wrong_password(batch_size, password_dim, device):
    """错误密码：第二维 one-hot，与 p* 正交且确定性"""
    p = torch.zeros(batch_size, password_dim, device=device)
    p[:, 1] = 1.0
    return p


# ========== 从 V12 直接复用的模块 ==========

class ResBlockNoNorm(nn.Module):
    """无归一化残差块（解码器用，让AdaIN在块外控制特征统计量）"""
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1),
        )
    def forward(self, x):
        return x + self.block(x)


def soften_mask(mask, kernel_size=7, sigma=2.0):
    """高斯模糊软化mask边缘"""
    padding = kernel_size // 2
    x = torch.arange(kernel_size, dtype=torch.float32, device=mask.device) - padding
    gauss_1d = torch.exp(-x ** 2 / (2 * sigma ** 2))
    gauss_2d = gauss_1d[:, None] * gauss_1d[None, :]
    gauss_2d = gauss_2d / gauss_2d.sum()
    gauss_2d = gauss_2d.view(1, 1, kernel_size, kernel_size)
    soft = F.conv2d(mask, gauss_2d, padding=padding)
    return soft.clamp(0, 1)


class ChaosModifier(nn.Module):
    """混沌密码修改器（从V12原封搬来，已验证有效）

    核心流程：
    1. 密码→seed_net→初始值x0
    2. x0→Logistic混沌迭代（无预热！）→混沌序列
    3. 混沌序列→chaos_to_code→通道向量（多样性tracking）
    4. 混沌序列→adain_net→N层AdaIN参数（gamma+beta）
    """
    def __init__(self, password_dim=16, adain_dims=None):
        super().__init__()
        if adain_dims is None:
            # 默认：8层U-Net解码器的通道数
            adain_dims = [512, 512, 512, 512, 256, 128, 64, 64]
        self.adain_dims = adain_dims
        chaos_dim = 512

        # 密码→混沌初始值
        self.seed_net = nn.Sequential(
            nn.Linear(password_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid()
        )
        for m in self.seed_net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.5)

        # 混沌序列→通道向量（多样性tracking）
        self.chaos_to_code = nn.Sequential(
            nn.Linear(chaos_dim, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 128), nn.Tanh(),
        )
        nn.init.normal_(self.chaos_to_code[-2].weight, 0, 0.01)
        nn.init.zeros_(self.chaos_to_code[-2].bias)

        # 混沌序列→N层AdaIN参数
        total_adain_params = sum(d * 2 for d in self.adain_dims)
        self.adain_net = nn.Sequential(
            nn.Linear(chaos_dim, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, total_adain_params),
        )
        nn.init.normal_(self.adain_net[-1].weight, 0, 0.01)  # 标准初始化
        nn.init.zeros_(self.adain_net[-1].bias)

    def generate_chaos(self, password, mu=4.0, chaos_len=512):
        """密码→混沌序列（不预热！float32下预热会磨掉差异）"""
        with torch.no_grad():
            x0 = self.seed_net(password).squeeze(-1)
            x0 = x0 * 0.98 + 0.01
            x = x0
            chaos = []
            for _ in range(chaos_len):
                x = mu * x * (1 - x)
                x = x.clamp(1e-7, 1 - 1e-7)
                chaos.append(x)
            chaos = torch.stack(chaos, dim=1)
            chaos = (chaos - 0.5) * (12.0 ** 0.5)
        return chaos

    def forward(self, password, tight_bounds=False, adain_mode=None):
        """adain_mode: tight | medium | loose（兼容 tight_bounds 布尔参数）"""
        if adain_mode is None:
            adain_mode = 'tight' if tight_bounds else 'loose'
        scales = {
            'tight': (0.15, 0.15),
            'medium': (0.22, 0.28),
            'medium_f': (0.22, 0.22),
            'medium_i': (0.22, 0.24),
            'loose': (0.30, 0.50),
        }
        gamma_scale, beta_scale = scales.get(adain_mode, scales['loose'])

        chaos = self.generate_chaos(password)
        chaos_code = self.chaos_to_code(chaos)

        adain_params = self.adain_net(chaos)
        adain_list = []
        offset = 0
        for dim in self.adain_dims:
            gamma = adain_params[:, offset:offset + dim]
            beta = adain_params[:, offset + dim:offset + dim * 2]
            gamma = 1.0 + torch.tanh(gamma) * gamma_scale
            beta = torch.tanh(beta) * beta_scale
            gamma = gamma.unsqueeze(-1).unsqueeze(-1)
            beta = beta.unsqueeze(-1).unsqueeze(-1)
            adain_list.append((gamma, beta))
            offset += dim * 2

        return chaos_code, adain_list


class PasswordSkipModulator(nn.Module):
    """chaos_code → 每层 skip 缩放系数 ∈ (0,1)，初值≈1 以兼容 v4f 权重。"""

    def __init__(self, code_dim=128, n_skips=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(code_dim, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, n_skips),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 2.5)

    def forward(self, chaos_code):
        return torch.sigmoid(self.net(chaos_code))


class PasswordSkipModulatorV2(nn.Module):
    """chaos_code → 每层 + 多区域 skip 缩放（v4k+ / v4kpp 口周区）。"""

    def __init__(self, code_dim=128, n_layers=5, n_regions=4):
        super().__init__()
        self.n_regions = n_regions
        self.layer_net = nn.Sequential(
            nn.Linear(code_dim, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, n_layers),
        )
        self.region_net = nn.Sequential(
            nn.Linear(code_dim, 32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(32, n_regions),
        )
        nn.init.zeros_(self.layer_net[-1].weight)
        nn.init.constant_(self.layer_net[-1].bias, 1.5)
        nn.init.zeros_(self.region_net[-1].weight)
        with torch.no_grad():
            if n_regions == 4:
                self.region_net[-1].bias.copy_(torch.tensor([2.0, 0.5, 0.3, 1.2]))
            else:
                self.region_net[-1].bias.copy_(torch.tensor([2.0, 0.5, 1.5]))

    def forward(self, chaos_code):
        layer_mod = torch.sigmoid(self.layer_net(chaos_code))
        region_mod = torch.sigmoid(self.region_net(chaos_code))
        return layer_mod, region_mod


class StructuralSkipAdapter(nn.Module):
    """skip 低频/高频混合，减轻纹理身份泄漏与双结构伪影。"""

    def __init__(self):
        super().__init__()
        self.mix = nn.Parameter(torch.tensor(1.1))

    def forward(self, x):
        low = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        w = torch.sigmoid(self.mix)
        return w * x + (1.0 - w) * low


LANDMARK_HEATMAP_CH = 10


def _scale_landmarks_to_hw(landmarks, height, width, coord_scale=125.0):
    """5 点关键点坐标 → 目标 H×W（与 alignment 一致按 125 缩放）。"""
    lm = landmarks.float().clone()
    lm[..., 0] = lm[..., 0] / coord_scale * width
    lm[..., 1] = lm[..., 1] / coord_scale * height
    return lm


def _gaussian_point_map(cx, cy, height, width, sigma):
    device = cx.device
    yy = torch.arange(height, device=device, dtype=torch.float32).view(1, 1, height, 1)
    xx = torch.arange(width, device=device, dtype=torch.float32).view(1, 1, 1, width)
    cx = cx.view(-1, 1, 1, 1)
    cy = cy.view(-1, 1, 1, 1)
    return torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))


def _gaussian_line_map(p0, p1, height, width, sigma):
    """点到线段距离的高斯热图。"""
    B = p0.size(0)
    device = p0.device
    yy = torch.arange(height, device=device, dtype=torch.float32).view(1, height, 1).expand(B, -1, width)
    xx = torch.arange(width, device=device, dtype=torch.float32).view(1, 1, width).expand(B, height, -1)
    x0 = p0[:, 0].view(B, 1, 1)
    y0 = p0[:, 1].view(B, 1, 1)
    x1 = p1[:, 0].view(B, 1, 1)
    y1 = p1[:, 1].view(B, 1, 1)
    dx, dy = x1 - x0, y1 - y0
    len2 = (dx * dx + dy * dy).clamp(min=1e-6)
    t = ((xx - x0) * dx + (yy - y0) * dy) / len2
    t = t.clamp(0.0, 1.0)
    proj_x = x0 + t * dx
    proj_y = y0 + t * dy
    dist2 = (xx - proj_x) ** 2 + (yy - proj_y) ** 2
    return torch.exp(-dist2 / (2 * sigma ** 2))


def render_landmark_heatmap(landmarks, height, width, coord_scale=125.0):
    """5 点 + 5 条结构边 → (B, 10, H, W)，无额外网络。"""
    lm = _scale_landmarks_to_hw(landmarks, height, width, coord_scale)
    sigma_pt = max(1.5, min(height, width) * 0.06)
    sigma_ln = max(1.0, min(height, width) * 0.04)
    channels = []
    for i in range(5):
        channels.append(_gaussian_point_map(lm[:, i, 0], lm[:, i, 1], height, width, sigma_pt))
    edges = [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4)]
    for i, j in edges:
        channels.append(
            _gaussian_line_map(lm[:, i], lm[:, j], height, width, sigma_ln).unsqueeze(1))
    return torch.cat(channels, dim=1)


class StructureOnlySkipAdapter(nn.Module):
    """浅层 skip 仅保留低频结构 + 边缘，剥离身份高频纹理（方案 A）。"""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.kernel_size = kernel_size
        self.residual_mix = nn.Parameter(torch.tensor(-2.0))

    @staticmethod
    def structure_map(x, kernel_size):
        pad = kernel_size // 2
        low = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)
        gray = low.mean(dim=1, keepdim=True)
        gx = F.pad(gray[:, :, :, 1:] - gray[:, :, :, :-1], (0, 1, 0, 0))
        gy = F.pad(gray[:, :, 1:, :] - gray[:, :, :-1, :], (0, 0, 0, 1))
        edge = (gx.pow(2) + gy.pow(2) + 1e-8).sqrt()
        edge = edge / (edge.amax(dim=(2, 3), keepdim=True) + 1e-6)
        scale = low.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        return low + edge.expand_as(low) * scale

    def forward(self, x):
        struct = self.structure_map(x, self.kernel_size)
        mix = torch.sigmoid(self.residual_mix)
        return mix * x + (1.0 - mix) * struct


# ========== Pix2Pix U-Net 生成器 ==========

class UNetDown(nn.Module):
    """U-Net 编码器单层：Conv→IN→LeakyReLU"""
    def __init__(self, in_ch, out_ch, use_norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=False)]
        if use_norm:
            layers.append(nn.InstanceNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class UNetUpAdaIN(nn.Module):
    """U-Net 解码器单层：ConvTranspose → AdaIN(密码调制) → ReLU → Skip连接

    关键：用AdaIN替代InstanceNorm，密码参数直接写在归一化参数里。
    Skip连接让编码器的空间信息直通解码器，保障人脸结构。
    """
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, skip, gamma, beta):
        """
        x:     上一层解码器输出 (B, in_ch, H, W)
        skip:  编码器对应层特征 (B, out_ch, 2H, 2W)
        gamma: AdaIN缩放 (B, out_ch, 1, 1)
        beta:  AdaIN偏移 (B, out_ch, 1, 1)
        """
        x = self.up(x)                          # (B, out_ch, 2H, 2W)
        x = self.dropout(x)
        # Skip连接：编码器特征直通
        x = torch.cat([x, skip], dim=1)          # (B, out_ch*2, 2H, 2W)
        # 合并后用1×1卷积降回 out_ch（让AdaIN维度匹配）
        # 但这里我们在外部做AdaIN，先返回合并后的特征
        return x, gamma, beta


class P2PGenerator(nn.Module):
    """Pix2Pix U-Net + CDMM 人脸匿名化生成器

    架构：7层U-Net（128×128图像专用，避免1×1瓶颈导致InstanceNorm崩溃）
    - 编码器7层下采样：128→64→32→16→8→4→2
    - 解码器7层上采样：2→4→8→16→32→64→128
    - 每层Skip连接：编码器特征直通解码器
    - 每层AdaIN调制：密码信号贯穿解码器全程
    - 最小空间2×2（非1×1），InstanceNorm可用

    参数量：~19M（精简版，单卡可训）
    """
    def __init__(self, password_dim=16, target_resolution=128, use_face_parser=True):
        super().__init__()
        self.target_resolution = target_resolution

        # ===== 编码器（6层下采样，精简通道）=====
        self.enc1 = UNetDown(3, 64, use_norm=False)     # 128→64
        self.enc2 = UNetDown(64, 128)                    # 64→32
        self.enc3 = UNetDown(128, 256)                   # 32→16
        self.enc4 = UNetDown(256, 256)                   # 16→8
        self.enc5 = UNetDown(256, 256)                   # 8→4
        self.enc6 = UNetDown(256, 256)                   # 4→2
        # bottleneck在2×2上操作
        self.bottleneck = nn.Sequential(
            ResBlockNoNorm(256),
            ResBlockNoNorm(256),
        )

        # ===== Skip连接通道对齐 =====
        # skip_conv对齐编码器输出到上一层解码器输出的通道数
        # dec5输入: cat(d6=256, skip5=256) = 512 → dec5输入256*2 ✓
        # dec4输入: cat(d5=256, skip4=256) = 512 → dec4输入256*2 ✓  
        # dec3输入: cat(d4=128, skip3=128) = 256 → dec3输入128*2 ✓
        # dec2输入: cat(d3=64, skip2=64) = 128 → dec2输入64*2 ✓
        # dec1输入: cat(d2=32, skip1=32) = 64 → dec1输入32*2 ✓
        self.skip_conv5 = nn.Conv2d(256, 256, 1)  # e5:256→256
        self.skip_conv4 = nn.Conv2d(256, 256, 1)  # e4:256→256 (对齐d5=256)
        self.skip_conv3 = nn.Conv2d(256, 128, 1)  # e3:256→128 (对齐d4=128)
        self.skip_conv2 = nn.Conv2d(128, 64, 1)   # e2:128→64  (对齐d3=64)
        self.skip_conv1 = nn.Conv2d(64, 32, 1)    # e1:64→32   (对齐d2=32)

        # ===== Skip门控 =====
        # 不做IN（IN会丢纹理细节导致模糊），改用可学习门控控制Skip流量
        # 门控初始化为0.08：降低Skip身份泄漏，主要靠AdaIN+解码器
        # face_recon会拉高门控（需要Skip传细节），identity推离会拉低
        self.skip_gate5 = nn.Parameter(torch.tensor(0.08))
        self.skip_gate4 = nn.Parameter(torch.tensor(0.08))
        self.skip_gate3 = nn.Parameter(torch.tensor(0.08))
        self.skip_gate2 = nn.Parameter(torch.tensor(0.08))
        self.skip_gate1 = nn.Parameter(torch.tensor(0.08))

        # ===== 解码器（6层上采样，每层AdaIN调制）=====
        # ConvTranspose输入 = cat(上一层输出, skip) → 通道翻倍
        self.dec6 = nn.ConvTranspose2d(256, 256, 4, 2, 1, bias=False)    # 2→4 (无Skip)
        self.dec5 = nn.ConvTranspose2d(256 + 256, 256, 4, 2, 1, bias=False)  # 4→8, skip=256
        self.dec4 = nn.ConvTranspose2d(256 + 256, 256, 4, 2, 1, bias=False)  # 8→16, skip=256
        self.dec3 = nn.ConvTranspose2d(256 + 128, 128, 4, 2, 1, bias=False)  # 16→32, skip=128
        self.dec2 = nn.ConvTranspose2d(128 + 64, 64, 4, 2, 1, bias=False)   # 32→64, skip=64
        self.dec1 = nn.ConvTranspose2d(64 + 32, 32, 4, 2, 1, bias=False)    # 64→128, skip=32

        # 解码器后处理（Conv精炼，无归一化层，让AdaIN控制统计量）
        self.dec_post6 = nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.LeakyReLU(0.2))
        self.dec_post5 = nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.LeakyReLU(0.2))
        self.dec_post4 = nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.LeakyReLU(0.2))
        self.dec_post3 = nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.LeakyReLU(0.2))
        self.dec_post2 = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.LeakyReLU(0.2))
        self.dec_post1 = nn.Sequential(nn.Conv2d(32, 32, 3, 1, 1), nn.LeakyReLU(0.2))

        self.to_rgb = nn.Sequential(
            nn.Conv2d(32, 3, 3, 1, 1),
            nn.Tanh()
        )

        # ===== CDMM 混沌密码修改器 =====
        # 6层AdaIN通道数（对应dec_post输出的通道）
        self.adain_dims = [256, 256, 256, 128, 64, 32]
        self.chaos_modifier = ChaosModifier(
            password_dim=password_dim,
            adain_dims=self.adain_dims
        )
        self.skip_modulator = PasswordSkipModulator(code_dim=128, n_skips=5)
        self.skip_modulator_v2 = PasswordSkipModulatorV2(code_dim=128, n_layers=5, n_regions=4)
        self.struct_skip_adapters = nn.ModuleList([StructuralSkipAdapter() for _ in range(5)])
        self.structure_only_adapters = nn.ModuleList([
            StructureOnlySkipAdapter(kernel_size=k)
            for k in (3, 3, 5, 5, 7)
        ])
        # v4s2: landmark 热图 → skip（仅 s2/s3 层，layer_idx 2,3）
        self.landmark_skip_proj = nn.ModuleDict({
            '2': nn.Conv2d(LANDMARK_HEATMAP_CH, 256, 1),
            '3': nn.Conv2d(LANDMARK_HEATMAP_CH, 128, 1),
        })
        self.landmark_blend = nn.ParameterDict({
            '2': nn.Parameter(torch.tensor(-0.5)),
            '3': nn.Parameter(torch.tensor(-0.5)),
        })

        # 面部解析
        self.face_parser = None
        if use_face_parser:
            try:
                from models.face_parser import FaceParser
                self.face_parser = FaceParser(device='cuda:0')
                self.face_parser.model.eval()
                for param in self.face_parser.model.parameters():
                    param.requires_grad = False
            except Exception as e:
                print('[P2P] FaceParser加载失败: %s' % str(e))

    def get_face_mask(self, img, target_size=128):
        if self.face_parser is not None:
            try:
                return self.face_parser.get_face_mask(img, target_size=(target_size, target_size))
            except Exception:
                pass
        B = img.size(0)
        return torch.ones(B, 1, target_size, target_size, device=img.device)

    def get_head_mask(self, img, target_size=128, dilate_pixels=5):
        """整头 mask（脸+发+帽），用于 v4u 全头匿名。"""
        if self.face_parser is not None:
            try:
                return self.face_parser.get_head_mask(
                    img, target_size=(target_size, target_size),
                    dilate_pixels=dilate_pixels)
            except Exception:
                pass
        B = img.size(0)
        return torch.ones(B, 1, target_size, target_size, device=img.device)

    @staticmethod
    def _dilate_mask_down(mask, pixels=7):
        if pixels <= 0:
            return mask
        k = pixels * 2 + 1
        return F.max_pool2d(mask, kernel_size=k, stride=1, padding=pixels)

    def get_zone_masks(self, img, target_size=128, merge_mid_perioral=False):
        """上/鼻/口周/下脸 zone mask，用于区域化 skip 调制。

        merge_mid_perioral=True 时合并鼻+口周为单一 mid（T 区），避免分区灰块。
        """
        B = img.size(0)
        device = img.device
        if self.face_parser is not None:
            try:
                sz = (target_size, target_size)
                upper = self.face_parser.get_region_mask(
                    img, {4, 5, 6, 7, 8}, target_size=sz)
                nose = self.face_parser.get_region_mask(img, {10}, target_size=sz)
                mouth = self.face_parser.get_region_mask(img, {11}, target_size=sz)
                lower = self.face_parser.get_region_mask(
                    img, {12, 13}, target_size=sz)
                if merge_mid_perioral:
                    mid = ((nose + self._dilate_mask_down(nose, pixels=7) + mouth).clamp(0, 1))
                    return {
                        'upper': soften_mask(upper),
                        'mid': soften_mask(mid),
                        'lower': soften_mask(lower),
                    }
                perioral = ((self._dilate_mask_down(nose, pixels=7) + mouth).clamp(0, 1))
                return {
                    'upper': soften_mask(upper),
                    'mid': soften_mask(nose),
                    'perioral': soften_mask(perioral),
                    'lower': soften_mask(lower),
                }
            except Exception:
                pass
        h = target_size
        y = torch.linspace(0, 1, h, device=device).view(1, 1, h, 1).expand(B, 1, h, h)
        if merge_mid_perioral:
            return {
                'upper': (y < 0.38).float(),
                'mid': ((y >= 0.38) & (y < 0.66)).float(),
                'lower': (y >= 0.62).float(),
            }
        return {
            'upper': (y < 0.38).float(),
            'mid': ((y >= 0.38) & (y < 0.52)).float(),
            'perioral': ((y >= 0.48) & (y < 0.66)).float(),
            'lower': (y >= 0.62).float(),
        }

    def get_nose_eye_mask(self, img, target_size=128):
        if self.face_parser is not None:
            try:
                nose = self.face_parser.get_region_mask(img, {10}, target_size=(target_size, target_size))
                eyes = self.face_parser.get_region_mask(img, {4, 5}, target_size=(target_size, target_size))
                return soften_mask((nose + eyes).clamp(0, 1))
            except Exception:
                pass
        B = img.size(0)
        m = torch.zeros(B, 1, target_size, target_size, device=img.device)
        m[:, :, target_size // 3:2 * target_size // 3, :] = 1.0
        return m

    def get_nose_perioral_mask(self, img, target_size=128):
        """鼻 + 眼 + 口周（人中/上唇），用于抑制双鼻重影 TV。"""
        if self.face_parser is not None:
            try:
                zones = self.get_zone_masks(img, target_size=target_size)
                eyes = self.face_parser.get_region_mask(
                    img, {4, 5}, target_size=(target_size, target_size))
                return soften_mask(
                    (zones['mid'] + zones['perioral'] + eyes).clamp(0, 1))
            except Exception:
                pass
        return self.get_nose_eye_mask(img, target_size=target_size)

    def _regional_skip_mod(self, layer_idx, layer_mod, region_mod, zone_masks, hw):
        """生成 B×1×H×W 的空间 skip 调制图。"""
        h, w = hw
        zu = F.interpolate(zone_masks['upper'], size=(h, w), mode='bilinear', align_corners=False)
        zm = F.interpolate(zone_masks['mid'], size=(h, w), mode='bilinear', align_corners=False)
        zl = F.interpolate(zone_masks['lower'], size=(h, w), mode='bilinear', align_corners=False)
        lm = layer_mod[:, layer_idx].view(-1, 1, 1, 1)
        ru = region_mod[:, 0].view(-1, 1, 1, 1)
        rm = region_mod[:, 1].view(-1, 1, 1, 1)
        if region_mod.size(1) >= 4 and 'perioral' in zone_masks:
            zp = F.interpolate(
                zone_masks['perioral'], size=(h, w), mode='bilinear', align_corners=False)
            rp = region_mod[:, 2].view(-1, 1, 1, 1)
            rl = region_mod[:, 3].view(-1, 1, 1, 1)
            occupied = (zu + zm + zp + zl).clamp(0, 1)
            rest = (1.0 - occupied).clamp(min=0)
            denom = zu + zm + zp + zl + rest + 1e-6
            return (ru * zu + rm * zm + rp * zp + rl * zl + lm * rest) / denom
        rest = (1.0 - (zu + zm + zl).clamp(0, 1)).clamp(min=0)
        lower_idx = 3 if region_mod.size(1) >= 4 else 2
        rl = region_mod[:, lower_idx].view(-1, 1, 1, 1)
        denom = zu + zm + zl + rest + 1e-6
        return (ru * zu + rm * zm + rl * zl + lm * rest) / denom

    def _apply_struct_skip(self, skip_feat, layer_idx, structural_skip):
        if not structural_skip:
            return skip_feat
        return self.struct_skip_adapters[layer_idx](skip_feat)

    def _apply_structure_only_skip(self, skip_feat, layer_idx, structure_only_skip, scale_key):
        if not structure_only_skip or scale_key > 3:
            return skip_feat
        return self.structure_only_adapters[layer_idx](skip_feat)

    def _apply_landmark_skip(self, enc_feat, landmarks, layer_idx, scale_key):
        """s2/s3 用 landmark 热图替代 encoder 边缘（A1）；s1 不调用（A2 保眼）。"""
        if landmarks is None or scale_key not in (2, 3):
            return enc_feat
        key = str(layer_idx)
        if key not in self.landmark_skip_proj:
            return enc_feat
        h, w = enc_feat.shape[2:]
        hm = render_landmark_heatmap(landmarks, h, w)
        proj = self.landmark_skip_proj[key](hm)
        low = F.avg_pool2d(enc_feat, kernel_size=5, stride=1, padding=2)
        mix = torch.sigmoid(self.landmark_blend[key])
        return mix * low + (1.0 - mix) * proj

    def _adain(self, x, gamma, beta):
        """AdaIN: γ·IN(x) + β，手动实现避免1×1时InstanceNorm崩溃"""
        mean = x.mean(dim=[2, 3], keepdim=True)
        std = x.std(dim=[2, 3], keepdim=True) + 1e-8
        return gamma * (x - mean) / std + beta

    def _in(self, x):
        """只做IN归一化（去身份统计量），不做密码调制"""
        mean = x.mean(dim=[2, 3], keepdim=True)
        std = x.std(dim=[2, 3], keepdim=True) + 1e-8
        return (x - mean) / std

    def forward(self, img, password, face_mask=None, tight_adain=False,
                adain_mode=None, skip_profile='default', pwd_cond_skip=False,
                pwd_cond_skip_v2=False, structural_skip=False, structure_only_skip=False,
                landmark_skip=False, landmarks=None, s1_mild_structure_skip=False,
                zone_masks=None, merge_mid_perioral=False, perioral_shallow_atten=1.0):
        """
        img:      (B, 3, 128, 128) 原始人脸 [-1, 1]
        password: (B, password_dim) 密码向量
        face_mask: (B, 1, H, W) 面部掩码
        tight_adain: 兼容旧接口；未指定 adain_mode 时 True→tight, False→loose
        adain_mode: tight | medium | loose
        skip_profile: default | anon | anon_mild | anon_mid | anon_deep
        pwd_cond_skip: v4k 全局层 skip 调制
        pwd_cond_skip_v2: v4k+ 层×区域 skip 调制
        structural_skip: 结构 skip 适配器（低频混合）
        structure_only_skip: 浅层 skip 仅传结构（边缘+低频）
        landmark_skip: s2/s3 用 5 点 landmark 热图作结构 skip（v4s2）
        s1_mild_structure_skip: v4s2 ep2+，s1 轻度 structure-only（保眼、减身份纹理）
        landmarks: (B, 5, 2) 关键点，与 alignment 同坐标系
        zone_masks: 可选预计算 zone masks

        返回: (anon_img, raw_output, enc_feat, chaos_code)
        """
        if adain_mode is None:
            adain_mode = 'tight' if tight_adain else 'loose'
        if skip_profile == 'anon':
            skip_scale = {1: 0.35, 2: 0.55, 3: 1.0, 4: 1.0, 5: 1.0}
        elif skip_profile == 'anon_mild':
            skip_scale = {1: 0.42, 2: 0.62, 3: 1.0, 4: 1.0, 5: 1.0}
        elif skip_profile == 'anon_mid':
            skip_scale = {1: 0.38, 2: 0.58, 3: 1.0, 4: 1.0, 5: 1.0}
        elif skip_profile == 'anon_deep':
            skip_scale = {1: 0.42, 2: 0.62, 3: 0.80, 4: 1.0, 5: 1.0}
        elif skip_profile == 'anon_ultra':
            skip_scale = {1: 0.35, 2: 0.55, 3: 0.65, 4: 0.75, 5: 0.85}
        else:
            skip_scale = {i: 1.0 for i in range(1, 6)}

        # 1. 编码器（7层下采样 + 保存Skip特征）
        e1 = self.enc1(img)     # (B, 64, 64, 64)
        e2 = self.enc2(e1)      # (B, 128, 32, 32)
        e3 = self.enc3(e2)      # (B, 256, 16, 16)
        e4 = self.enc4(e3)      # (B, 256, 8, 8)
        e5 = self.enc5(e4)      # (B, 256, 4, 4)
        e6 = self.enc6(e5)      # (B, 256, 2, 2)
        e6 = self.bottleneck(e6) # (B, 256, 2, 2) bottleneck ResBlocks

        enc_feat = e6

        # 2. CDMM：密码→6层AdaIN参数
        chaos_code, adain_list = self.chaos_modifier(password, adain_mode=adain_mode)

        skip_mod = None
        layer_mod_v2, region_mod_v2 = None, None
        if pwd_cond_skip_v2:
            layer_mod_v2, region_mod_v2 = self.skip_modulator_v2(chaos_code)
            if zone_masks is None:
                zone_masks = self.get_zone_masks(
                    img, target_size=self.target_resolution,
                    merge_mid_perioral=merge_mid_perioral)
        elif pwd_cond_skip:
            skip_mod = self.skip_modulator(chaos_code)

        def _pwd_skip_scale(layer_idx):
            if skip_mod is None:
                return 1.0
            return skip_mod[:, layer_idx].view(-1, 1, 1, 1)

        def _build_skip(enc_feat, conv, gate, layer_idx, scale_key):
            feat = enc_feat
            if landmark_skip:
                feat = self._apply_landmark_skip(feat, landmarks, layer_idx, scale_key)
                if s1_mild_structure_skip and scale_key == 1:
                    feat = self.structure_only_adapters[layer_idx](feat)
            elif structure_only_skip:
                feat = self._apply_structure_only_skip(
                    feat, layer_idx, structure_only_skip, scale_key)
            feat = conv(feat)
            if structural_skip and not structure_only_skip:
                feat = self.struct_skip_adapters[layer_idx](feat)
            s = gate * feat * skip_scale[scale_key]
            if layer_mod_v2 is not None:
                hw = feat.shape[2:]
                s = s * self._regional_skip_mod(
                    layer_idx, layer_mod_v2, region_mod_v2, zone_masks, hw)
                if (perioral_shallow_atten < 1.0 and layer_idx >= 3
                        and zone_masks is not None and 'perioral' in zone_masks):
                    zp = F.interpolate(
                        zone_masks['perioral'], size=hw,
                        mode='bilinear', align_corners=False)
                    boost = 1.0 - (1.0 - perioral_shallow_atten) * zp
                    s = s * boost
            elif skip_mod is not None:
                s = s * _pwd_skip_scale(layer_idx)
            return s

        # 3. 解码器（6层上采样 + Skip门控 + AdaIN）
        d6 = self.dec6(e6)
        d6 = self._adain(d6, adain_list[0][0], adain_list[0][1])
        d6 = self.dec_post6(d6)

        s5 = _build_skip(e5, self.skip_conv5, self.skip_gate5, 0, 5)
        d5 = self.dec5(torch.cat([d6, s5], dim=1))
        d5 = self._adain(d5, adain_list[1][0], adain_list[1][1])
        d5 = self.dec_post5(d5)

        s4 = _build_skip(e4, self.skip_conv4, self.skip_gate4, 1, 4)
        d4 = self.dec4(torch.cat([d5, s4], dim=1))
        d4 = self._adain(d4, adain_list[2][0], adain_list[2][1])
        d4 = self.dec_post4(d4)

        s3 = _build_skip(e3, self.skip_conv3, self.skip_gate3, 2, 3)
        d3 = self.dec3(torch.cat([d4, s3], dim=1))
        d3 = self._adain(d3, adain_list[3][0], adain_list[3][1])
        d3 = self.dec_post3(d3)

        s2 = _build_skip(e2, self.skip_conv2, self.skip_gate2, 3, 2)
        d2 = self.dec2(torch.cat([d3, s2], dim=1))
        d2 = self._adain(d2, adain_list[4][0], adain_list[4][1])
        d2 = self.dec_post2(d2)

        s1 = _build_skip(e1, self.skip_conv1, self.skip_gate1, 4, 1)
        d1 = self.dec1(torch.cat([d2, s1], dim=1))
        d1 = self._adain(d1, adain_list[5][0], adain_list[5][1])
        d1 = self.dec_post1(d1)

        # 4. 输出RGB
        raw_output = self.to_rgb(d1)  # (B, 3, 128, 128)

        # 5. 软遮罩融合
        if face_mask is None:
            with torch.no_grad():
                face_mask = self.get_face_mask(img, target_size=self.target_resolution)
                face_mask = soften_mask(face_mask)
        bg_mask = 1.0 - face_mask
        anon_img = raw_output * face_mask + img * bg_mask

        return anon_img, raw_output, enc_feat, chaos_code


class PatchDiscriminator(nn.Module):
    """PatchGAN判别器（与V12一致）"""
    def __init__(self, in_channels=3, base_ch=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch * 2, 4, 2, 1),
            nn.InstanceNorm2d(base_ch * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 4, 4, 2, 1),
            nn.InstanceNorm2d(base_ch * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 4, base_ch * 8, 4, 1, 1),
            nn.InstanceNorm2d(base_ch * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 8, 1, 4, 1, 1),
        )

    def forward(self, img):
        return self.model(img)


if __name__ == '__main__':
    print("=" * 60)
    print("Pix2Pix U-Net + CDMM 人脸匿名化生成器 - 测试")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    G = P2PGenerator(password_dim=16, use_face_parser=False).to(device)
    D = PatchDiscriminator().to(device)

    g_params = sum(p.numel() for p in G.parameters())
    d_params = sum(p.numel() for p in D.parameters())
    g_train = sum(p.numel() for p in G.parameters() if p.requires_grad)
    print("生成器参数: {:,} (可训练: {:,})".format(g_params, g_train))
    print("判别器参数: {:,}".format(d_params))

    B = 2
    img = torch.randn(B, 3, 128, 128).to(device)
    pwd = torch.randn(B, 16).to(device)

    anon, raw_out, enc_feat, chaos_code = G(img, pwd)
    print("\n输入: %s" % str(img.shape))
    print("输出: %s, 范围: [%.2f, %.2f]" % (str(anon.shape), anon.min().item(), anon.max().item()))
    print("编码特征: %s" % str(enc_feat.shape))
    print("混沌码: %s" % str(chaos_code.shape))

    # 判别器
    d_out = D(anon)
    print("判别器输出: %s" % str(d_out.shape))

    # 密码敏感性
    pwd2 = torch.randn(B, 16).to(device)
    anon2, _, _, _ = G(img, pwd2)
    diff = (anon - anon2).abs().mean().item()
    print("\n不同密码生成差异: %.6f" % diff)

    # 梯度通路
    loss = anon.mean() + F.cosine_similarity(chaos_code, chaos_code).mean()
    loss.backward()
    adain_grad = G.chaos_modifier.adain_net[-1].weight.grad
    enc_grad = G.enc1.model[0].weight.grad
    print("AdaIN梯度: %s" % ("OK" if adain_grad is not None and adain_grad.abs().sum() > 0 else "FAILED"))
    print("编码器梯度: %s" % ("OK" if enc_grad is not None and enc_grad.abs().sum() > 0 else "FAILED"))

    print("\nP2P+CDMM 测试完成!")


# ========== RecoveryNet 可逆恢复模块 ==========

class RecoveryNet(nn.Module):
    """可逆恢复网络：匿名脸 + 正确密码 → 原脸
    
    设计原则：
    1. 轻量：恢复比生成简单（已知匿名脸结构，只需"反向映射"）
    2. 密码条件化：正确密码→精准恢复，错误密码→噪声/乱图
    3. 独立于生成器：不共享权重，避免信息泄漏
    
    架构：4层编码器 + 4层解码器 + AdaIN密码调制
    参数量：~3M（远小于生成器的16M）
    """
    def __init__(self, password_dim=16):
        super().__init__()
        
        # 密码→AdaIN参数（只调2层：中间层+高层）
        self.pwd_net = nn.Sequential(
            nn.Linear(password_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 64),
        )
        nn.init.normal_(self.pwd_net[-1].weight, 0, 0.01)
        nn.init.zeros_(self.pwd_net[-1].bias)
        
        # 编码器（4层下采样）
        self.enc1 = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.LeakyReLU(0.2))       # 128→64
        self.enc2 = nn.Sequential(nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(0.2))       # 64→32
        self.enc3 = nn.Sequential(nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(0.2))      # 32→16
        self.enc4 = nn.Sequential(nn.Conv2d(128, 256, 4, 2, 1), nn.LeakyReLU(0.2))     # 16→8
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 256, 3, 1, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(256, 256, 3, 1, 1), nn.LeakyReLU(0.2),
        )
        
        # 解码器（4层上采样 + Skip）
        self.dec4 = nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False)  # 8→16
        self.dec3 = nn.ConvTranspose2d(128 + 128, 64, 4, 2, 1, bias=False)  # 16→32
        self.dec2 = nn.ConvTranspose2d(64 + 64, 32, 4, 2, 1, bias=False)   # 32→64
        self.dec1 = nn.ConvTranspose2d(32 + 32, 3, 4, 2, 1, bias=False)    # 64→128
        
        # 后处理
        self.dec_post4 = nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.LeakyReLU(0.2))
        self.dec_post3 = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.LeakyReLU(0.2))
        self.dec_post2 = nn.Sequential(nn.Conv2d(32, 32, 3, 1, 1), nn.LeakyReLU(0.2))
        
        self.to_rgb = nn.Sequential(nn.Conv2d(3, 3, 3, 1, 1), nn.Tanh())
    
    def _adain(self, x, gamma, beta):
        """AdaIN调制"""
        mean = x.mean(dim=[2, 3], keepdim=True)
        std = x.std(dim=[2, 3], keepdim=True) + 1e-8
        return gamma * (x - mean) / std + beta
    
    def forward(self, anon_img, password):
        """
        anon_img: (B, 3, 128, 128) 匿名化图像
        password: (B, password_dim) 密码向量
        返回: (B, 3, 128, 128) 恢复的原图
        """
        # 密码→AdaIN参数（只调2组：bottleneck层）
        pwd_feat = self.pwd_net(password)
        # 256通道的gamma/beta，从64维密码特征映射
        gamma1 = 1.0 + torch.tanh(pwd_feat[:, :32]).unsqueeze(-1).unsqueeze(-1) * 0.3
        beta1 = torch.tanh(pwd_feat[:, 32:64]).unsqueeze(-1).unsqueeze(-1) * 0.5
        # 32→256：每个值重复8次
        gamma1 = gamma1.repeat(1, 8, 1, 1)  # (B, 256, 1, 1)
        beta1 = beta1.repeat(1, 8, 1, 1)    # (B, 256, 1, 1)
        
        # 编码
        e1 = self.enc1(anon_img)   # (B, 32, 64, 64)
        e2 = self.enc2(e1)         # (B, 64, 32, 32)
        e3 = self.enc3(e2)         # (B, 128, 16, 16)
        e4 = self.enc4(e3)         # (B, 256, 8, 8)
        
        # Bottleneck + AdaIN
        b = self.bottleneck(e4)
        b = self._adain(b, gamma1, beta1)
        
        # 解码 + Skip
        d4 = self.dec4(b)                                        # (B, 128, 16, 16)
        d4 = self.dec_post4(d4)
        d3 = self.dec3(torch.cat([d4, e3], dim=1))               # (B, 64, 32, 32)
        d3 = self.dec_post3(d3)
        d2 = self.dec2(torch.cat([d3, e2], dim=1))               # (B, 32, 64, 64)
        d2 = self.dec_post2(d2)
        d1 = self.dec1(torch.cat([d2, e1], dim=1))               # (B, 3, 128, 128)
        
        recovered = self.to_rgb(d1)
        return recovered
