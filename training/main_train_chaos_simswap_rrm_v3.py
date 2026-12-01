#!/usr/bin/env python3
"""
ChaosSimSwap RRM v3：对齐 crop + masked L1 + rec0 锚定 + 门控残差。

训练管线（与评测 v3 一致，均在 224 对齐脸图上）：
  orig_crop → anon=G(orig,z_swap) → rec0=G(anon,z_dec) → rec=RRM_gated(anon,rec0,z_dec)

损失：
  masked_L1(rec, orig) + L1(rec, rec0) + id_rec + VGG + 不许比 rec0 更差的 VGG 惩罚
  id_rec0 高时降低 id loss 权重、减小 RRM gate（推理侧亦门控）
"""

import os
import os.path as osp
import subprocess
import sys

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

import torch
torch.backends.cudnn.enabled = False
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

import datasets
from models.chaos_simswap_core import SimSwapTrainCore
from models.chaos_simswap_mapper import PasswordLatentMapper
from models.chaos_simswap_rrm import RecoveryRefinementModuleV3
from models.format_preserving_encryptor import FormatPreservingEncryptor
from models.p2p_generator import soften_mask
from models.v6_loss import VGGFeatureExtractor
from utils.util import generate_code, set_requires_grad


class TrainConfig:
    data_root = '/mnt/data/wy_projects/face-identity-transformer-master/data_root'
    simswap_root = '/mnt/data/yc_projects/SimSwap-main'
    init_ckpt = 'checkpoints/chaos_simswap_finetune/checkpoint_ep3.pth.tar'

    batch_size = 4
    workers = 4
    image_size = 128
    crop_size = 224
    password_dim = 16

    epochs = 5
    max_steps_per_epoch = 2000
    lr_rrm = 1.2e-4

    lambda_rec_id = 6.0
    lambda_rec_id_high = 1.5
    id_rec0_high_thresh = 0.85

    lambda_rec_l1 = 14.0
    lambda_rec_l1_anchor = 6.0
    lambda_rec_vgg = 2.0
    lambda_rec_vs_rec0 = 4.0

    gate_thresh = 0.88
    gate_k = 30.0

    ckpt_dir = 'checkpoints/chaos_simswap_rrm_v3'


def build_loader(cfg):
    transform = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size), Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    args = type('obj', (object,), {
        'evaluate': False, 'during_training': True,
        'data_root': cfg.data_root, 'test_size': cfg.batch_size,
    })()
    ds = datasets.CASIA(train=True, transform=transform, args=args)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                      num_workers=cfg.workers, pin_memory=True)


def masked_l1(a, b, mask):
    m = mask.expand_as(a)
    return ((a - b).abs() * m).sum() / (m.sum() + 1e-6)


def face_mask_ellipse(landmarks, out_h, out_w, img_size, device):
    """由 5 点 landmarks 生成椭圆脸 mask，映射到 out_h×out_w。"""
    B = landmarks.size(0)
    scale = float(out_w) / float(img_size)
    lm = landmarks.float() * scale
    masks = []
    for b in range(B):
        pts = lm[b]
        cx = pts[:, 0].mean()
        cy = pts[:, 1].mean()
        rx = (pts[:, 0].max() - pts[:, 0].min()) * 0.55 + 8.0
        ry = (pts[:, 1].max() - pts[:, 1].min()) * 0.65 + 10.0
        yy, xx = torch.meshgrid(
            torch.arange(out_h, device=device, dtype=torch.float32),
            torch.arange(out_w, device=device, dtype=torch.float32),
            indexing='ij',
        )
        m = (((xx - cx) / (rx + 1e-6)) ** 2 + ((yy - cy) / (ry + 1e-6)) ** 2 <= 1.0).float()
        masks.append(m.unsqueeze(0))
    mask = torch.stack(masks, dim=0)
    return soften_mask(mask)


def vgg_rec_loss(vgg, rec, target):
    rec_n = rec * 2.0 - 1.0
    tgt_n = target * 2.0 - 1.0
    if rec.is_cuda and not next(vgg.parameters()).is_cuda:
        vgg = vgg.to(rec.device)
    fr = vgg(rec_n)
    ft = vgg(tgt_n)
    loss = 0.0
    n = 0
    for k in fr:
        loss = loss + (fr[k] - ft[k].detach()).pow(2).mean()
        n += 1
    return loss / max(n, 1)


def load_init(core, mapper, cfg):
    ckpt = torch.load(cfg.init_ckpt, map_location='cpu')
    mapper.load_state_dict(ckpt['mapper'])
    core.netG.load_state_dict(ckpt['netG_partial'], strict=False)
    print('frozen init from %s' % cfg.init_ckpt)


def freeze_all_but_rrm(core, mapper, fpe):
    core.eval()
    mapper.eval()
    set_requires_grad(core.netG, False)
    set_requires_grad(mapper, False)
    set_requires_grad(fpe, False)
    for p in core.netArc.parameters():
        p.requires_grad = False


def id_loss_weight(cfg, id_rec0_per_sample):
    """rec0 已好时降低 identity loss，避免破坏像素。"""
    w = torch.where(
        id_rec0_per_sample >= cfg.id_rec0_high_thresh,
        torch.full_like(id_rec0_per_sample, cfg.lambda_rec_id_high),
        torch.full_like(id_rec0_per_sample, cfg.lambda_rec_id),
    )
    return w.mean()


def train_epoch(core, mapper, rrm, fpe, vgg, loader, opt, cfg, epoch, device):
    rrm.train()
    stats = {
        'loss': [], 'id_rec': [], 'id_rec0': [], 'l1_rec': [],
        'vgg_ratio': [], 'gate_alpha': [],
    }
    pbar = tqdm(loader, desc='rrm3-ep%d' % (epoch + 1), total=cfg.max_steps_per_epoch)

    for step, (img, _, landmarks, _) in enumerate(pbar):
        if step >= cfg.max_steps_per_epoch:
            break
        img = img.to(device)
        landmarks = landmarks.to(device)
        img_att = core.img_att_from_normed(img)
        face_mask = face_mask_ellipse(
            landmarks, img_att.size(2), img_att.size(3), cfg.image_size, device)

        with torch.no_grad():
            z_orig = core.latent_from_att(img_att)
            z_p, _, _, _ = generate_code(
                cfg.password_dim, img.size(0), device, inv=False,
                use_minus_one='half', gen_random_WR=False)
            z_enc, _ = fpe.encrypt(z_orig, z_p)
            z_swap = mapper(z_enc, z_p)
            anon = core.swap(img_att, z_swap)
            z_dec = fpe.decrypt(z_enc, password=z_p)
            rec0 = core.swap(anon, z_dec)
            z_rec0 = core.latent_from_att(rec0)
            id_rec0_vec = F.cosine_similarity(z_rec0, z_orig, dim=1)
            id_rec0 = id_rec0_vec.mean()
            vgg_base = vgg_rec_loss(vgg, rec0, img_att)

        rec = rrm(
            anon, rec0, z_dec,
            id_rec0=id_rec0_vec.detach(),
            gate_thresh=cfg.gate_thresh,
            gate_k=cfg.gate_k,
        )
        z_rec = core.latent_from_att(rec)
        id_rec_vec = F.cosine_similarity(z_rec, z_orig, dim=1)
        id_rec = id_rec_vec.mean()

        w_id = id_loss_weight(cfg, id_rec0_vec.detach())
        loss_id = (1 - id_rec) * w_id
        loss_l1 = masked_l1(rec, img_att, face_mask) * cfg.lambda_rec_l1
        loss_anchor = masked_l1(rec, rec0.detach(), face_mask) * cfg.lambda_rec_l1_anchor
        vgg_rec = vgg_rec_loss(vgg, rec, img_att)
        vgg_ratio = vgg_rec / (vgg_base.detach() + 1e-4)
        loss_vgg = vgg_ratio * cfg.lambda_rec_vgg
        loss_vs_rec0 = F.relu(vgg_rec - vgg_base.detach()) * cfg.lambda_rec_vs_rec0

        loss = loss_id + loss_l1 + loss_anchor + loss_vgg + loss_vs_rec0
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rrm.parameters(), 3.0)
        opt.step()

        gate_alpha = torch.sigmoid(
            cfg.gate_k * (cfg.gate_thresh - id_rec0_vec.detach())).mean().item()
        l1_val = masked_l1(rec.detach(), img_att, face_mask).item()

        stats['loss'].append(loss.item())
        stats['id_rec'].append(id_rec.item())
        stats['id_rec0'].append(id_rec0.item())
        stats['l1_rec'].append(l1_val)
        stats['vgg_ratio'].append(vgg_ratio.item())
        stats['gate_alpha'].append(gate_alpha)
        pbar.set_postfix({
            'L': '%.2f' % loss.item(),
            'r0': '%.3f' % id_rec0.item(),
            'rec': '%.3f' % id_rec.item(),
            'l1': '%.3f' % l1_val,
            'ga': '%.2f' % gate_alpha,
        })

    return {k: sum(v) / max(len(v), 1) for k, v in stats.items()}


def save_ckpt(core, mapper, rrm, cfg, epoch, stats):
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    path = osp.join(cfg.ckpt_dir, 'checkpoint_ep%d.pth.tar' % (epoch + 1))
    torch.save({
        'epoch': epoch,
        'mapper': mapper.state_dict(),
        'rrm': rrm.state_dict(),
        'netG_partial': core.netG.state_dict(),
        'unfreeze_g_blocks': 0,
        'stats': stats,
        'variant': 'chaos_simswap_rrm_v3_aligned_crop',
        'rrm_class': 'RecoveryRefinementModuleV3',
        'gate_thresh': cfg.gate_thresh,
        'gate_k': cfg.gate_k,
    }, path)
    print('  saved %s' % path)
    return path


def run_unified_eval(cfg, ckpt_path):
    py = sys.executable
    root = osp.dirname(osp.abspath(__file__))
    specs = [
        ('chaos_simswap_unified_std24_v3', 'configs/val_standard24.txt', 0),
        ('chaos_simswap_unified_front20_v3', 'configs/val_front20.txt', 0),
        ('chaos_simswap_unified_advisor5_v3', 'configs/val_advisor5.txt', 0),
    ]
    for tag, val_list, max_img in specs:
        cmd = [
            py, '-u', osp.join(root, 'scripts', 'test_chaos_simswap_unified.py'),
            '--tag', tag,
            '--val_list', val_list,
            '--max_images', str(max_img),
            '--ckpt', ckpt_path,
            '--data_root', cfg.data_root,
            '--simswap_root', cfg.simswap_root,
            '--num_passwords', '3',
            '--protocol', 'v3',
        ]
        print('>>> unified test v3:', tag)
        subprocess.run(cmd, cwd=root)


def main():
    cfg = TrainConfig()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    core = SimSwapTrainCore(cfg.simswap_root, unfreeze_g_blocks=0).to(device)
    mapper = PasswordLatentMapper().to(device)
    rrm = RecoveryRefinementModuleV3().to(device)
    fpe = FormatPreservingEncryptor(identity_dim=512, password_dim=16, num_rounds=4).to(device)
    vgg = VGGFeatureExtractor(layers=['conv1_2', 'conv2_2']).to(device)

    load_init(core, mapper, cfg)
    freeze_all_but_rrm(core, mapper, fpe)

    opt = torch.optim.Adam(rrm.parameters(), lr=cfg.lr_rrm, betas=(0.5, 0.999))
    loader = build_loader(cfg)

    last = None
    for ep in range(cfg.epochs):
        stats = train_epoch(core, mapper, rrm, fpe, vgg, loader, opt, cfg, ep, device)
        print('ep%d stats: %s' % (ep + 1, stats))
        last = save_ckpt(core, mapper, rrm, cfg, ep, stats)

    if last:
        run_unified_eval(cfg, last)


if __name__ == '__main__':
    main()
