#!/usr/bin/env python3
"""
ChaosSimSwap 微调：密码 → 不同人脸；恢复仍用 FPE 解密 z_orig（不经 mapper）。

匿名：z_enc = FPE(z_orig,p) → z_swap = Mapper(z_enc,p) → G(img, z_swap)
恢复：z_orig = decrypt(token,p) → G(anon, z_orig)   # 混沌逆向，无 mapper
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
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

import datasets
from models.chaos_simswap_core import SimSwapTrainCore
from models.chaos_simswap_mapper import PasswordLatentMapper
from models.format_preserving_encryptor import FormatPreservingEncryptor
from utils.util import alignment, generate_code, set_requires_grad


class TrainConfig:
    data_root = '/mnt/data/wy_projects/face-identity-transformer-master/data_root'
    simswap_root = '/mnt/data/yc_projects/SimSwap-main'

    batch_size = 4
    workers = 4
    image_size = 128
    password_dim = 16

    epochs = 3
    max_steps_per_epoch = 1500
    lr_mapper = 2e-4
    lr_g = 5e-5
    unfreeze_g_blocks = 3

    lambda_id_toward = 4.0
    lambda_id_away = 6.0
    lambda_pwd_div = 8.0
    lambda_rec_id = 6.0
    lambda_rec_l1 = 2.0
    pwd_div_margin = 0.35

    ckpt_dir = 'checkpoints/chaos_simswap_finetune'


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


def train_epoch(core, mapper, fpe, loader, opt, cfg, epoch, device):
    core.train()
    mapper.train()
    stats = {'loss': [], 'id_away': [], 'pwd_div': [], 'id_rec': []}
    pbar = tqdm(loader, desc='cs-ep%d' % (epoch + 1), total=cfg.max_steps_per_epoch)

    for step, (img, _, landmarks, _) in enumerate(pbar):
        if step >= cfg.max_steps_per_epoch:
            break
        img = img.to(device)
        landmarks = landmarks.to(device)
        B = img.size(0)

        img_att = core.img_att_from_normed(img)
        with torch.no_grad():
            z_orig = core.latent_from_att(img_att)

        z_p1, _, z_p2, _ = generate_code(
            cfg.password_dim, B, device, inv=False,
            use_minus_one='half', gen_random_WR=False)

        z_enc1, _ = fpe.encrypt(z_orig, z_p1)
        z_enc2, _ = fpe.encrypt(z_orig, z_p2)
        z_swap1 = mapper(z_enc1, z_p1)
        z_swap2 = mapper(z_enc2, z_p2)

        anon1 = core.swap(img_att, z_swap1)
        anon2 = core.swap(img_att, z_swap2)

        z_a1 = core.latent_from_att(anon1)
        z_a2 = core.latent_from_att(anon2)

        loss_toward = (
            (1 - F.cosine_similarity(z_a1, z_swap1, dim=1)).mean()
            + (1 - F.cosine_similarity(z_a2, z_swap2, dim=1)).mean()
        ) * cfg.lambda_id_toward

        loss_away = (
            F.cosine_similarity(z_a1, z_orig, dim=1).mean()
            + F.cosine_similarity(z_a2, z_orig, dim=1).mean()
        ) * cfg.lambda_id_away

        cos_cross = F.cosine_similarity(z_a1, z_a2, dim=1)
        loss_div = F.relu(cos_cross - cfg.pwd_div_margin).mean() * cfg.lambda_pwd_div

        # 恢复：FPE 解密 z_orig，不经 mapper
        z_dec = fpe.decrypt(z_enc1, password=z_p1)
        rec = core.swap(anon1, z_dec)
        z_rec = core.latent_from_att(rec)
        loss_rec_id = (1 - F.cosine_similarity(z_rec, z_orig, dim=1)).mean() * cfg.lambda_rec_id
        loss_rec_l1 = F.l1_loss(rec, img_att) * cfg.lambda_rec_l1

        loss = loss_toward + loss_away + loss_div + loss_rec_id + loss_rec_l1
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(mapper.parameters()) + core.trainable_parameters(), 5.0)
        opt.step()

        id_away = F.cosine_similarity(z_a1, z_orig, dim=1).mean().item()
        id_rec = F.cosine_similarity(z_rec, z_orig, dim=1).mean().item()
        stats['loss'].append(loss.item())
        stats['id_away'].append(id_away)
        stats['pwd_div'].append(cos_cross.mean().item())
        stats['id_rec'].append(id_rec)
        pbar.set_postfix({
            'L': '%.2f' % loss.item(),
            'away': '%.3f' % id_away,
            'div': '%.3f' % cos_cross.mean().item(),
            'rec': '%.3f' % id_rec,
        })

    return {k: sum(v) / max(len(v), 1) for k, v in stats.items()}


def save_ckpt(core, mapper, cfg, epoch, stats):
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    path = osp.join(cfg.ckpt_dir, 'checkpoint_ep%d.pth.tar' % (epoch + 1))
    g_trainable = {k: v for k, v in core.netG.state_dict().items()
                   if any(k in name for name in [
                       n for n, p in core.netG.named_parameters() if p.requires_grad])}
    # save full G + mapper for inference
    torch.save({
        'epoch': epoch,
        'mapper': mapper.state_dict(),
        'netG_partial': core.netG.state_dict(),
        'unfreeze_g_blocks': cfg.unfreeze_g_blocks,
        'stats': stats,
        'variant': 'chaos_simswap_finetune',
    }, path)
    print('  saved %s' % path)
    return path


def run_eval(cfg, ckpt_path):
    py = sys.executable
    root = osp.dirname(osp.abspath(__file__))
    cmd = [
        py, '-u', osp.join(root, 'scripts', 'test_simswap_fpe_full.py'),
        '--tag', 'chaos_simswap_fpe_std24_ft',
        '--val_list', 'configs/val_standard24.txt',
        '--max_images', '0',
        '--mapper_ckpt', ckpt_path,
        '--data_root', cfg.data_root,
        '--simswap_root', cfg.simswap_root,
    ]
    subprocess.run(cmd, cwd=root)


def main():
    cfg = TrainConfig()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    core = SimSwapTrainCore(cfg.simswap_root, unfreeze_g_blocks=cfg.unfreeze_g_blocks).to(device)
    mapper = PasswordLatentMapper().to(device)
    fpe = FormatPreservingEncryptor(identity_dim=512, password_dim=16, num_rounds=4).to(device)
    set_requires_grad(fpe, False)

    opt = torch.optim.Adam([
        {'params': mapper.parameters(), 'lr': cfg.lr_mapper},
        {'params': core.trainable_parameters(), 'lr': cfg.lr_g},
    ], betas=(0.5, 0.999))

    loader = build_loader(cfg)
    last = None
    for ep in range(cfg.epochs):
        stats = train_epoch(core, mapper, fpe, loader, opt, cfg, ep, device)
        print('ep%d stats: %s' % (ep + 1, stats))
        last = save_ckpt(core, mapper, cfg, ep, stats)

    if last:
        run_eval(cfg, last)


if __name__ == '__main__':
    main()
