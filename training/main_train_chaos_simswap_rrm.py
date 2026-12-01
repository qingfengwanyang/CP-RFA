#!/usr/bin/env python3
"""
ChaosSimSwap + RRM 微调：强化视觉恢复 + 保持密码差异匿名。

恢复：rec0 = SimSwap(decrypt(token), anon) → rec = RRM(anon, rec0, z_orig)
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
from models.chaos_simswap_rrm import RecoveryRefinementModule
from models.format_preserving_encryptor import FormatPreservingEncryptor
from models.v6_loss import VGGFeatureExtractor
from utils.util import generate_code, set_requires_grad


class TrainConfig:
    data_root = '/mnt/data/wy_projects/face-identity-transformer-master/data_root'
    simswap_root = '/mnt/data/yc_projects/SimSwap-main'
    init_ckpt = 'checkpoints/chaos_simswap_finetune/checkpoint_ep3.pth.tar'

    batch_size = 4
    workers = 4
    image_size = 128
    password_dim = 16

    epochs = 3
    max_steps_per_epoch = 1500
    lr_rrm = 2e-4
    lr_mapper = 5e-5
    lr_g = 1e-5
    unfreeze_g_blocks = 3

    lambda_id_toward = 3.0
    lambda_id_away = 5.0
    lambda_pwd_div = 6.0
    lambda_rec_id = 10.0
    lambda_rec_l1 = 5.0
    lambda_rec_vgg = 3.0
    pwd_div_margin = 0.30

    ckpt_dir = 'checkpoints/chaos_simswap_rrm'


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


def vgg_rec_loss(vgg, rec, target):
    """浅层 VGG 感知损失，rec/target 为 [0,1]。"""
    rec_n = rec * 2.0 - 1.0
    tgt_n = target * 2.0 - 1.0
    if rec.is_cuda and not next(vgg.parameters()).is_cuda:
        vgg = vgg.to(rec.device)
    fr = vgg(rec_n)
    ft = vgg(tgt_n)
    loss = 0.0
    for k in fr:
        loss = loss + (fr[k] - ft[k].detach()).pow(2).mean()
    return loss / max(len(fr), 1)


def load_init(core, mapper, cfg):
    if not osp.isfile(cfg.init_ckpt):
        print('no init ckpt: %s' % cfg.init_ckpt)
        return
    ckpt = torch.load(cfg.init_ckpt, map_location='cpu')
    mapper.load_state_dict(ckpt['mapper'])
    core.netG.load_state_dict(ckpt['netG_partial'], strict=False)
    print('warm-start from %s' % cfg.init_ckpt)


def train_epoch(core, mapper, rrm, fpe, vgg, loader, opt, cfg, epoch, device):
    core.train()
    mapper.train()
    rrm.train()
    stats = {'loss': [], 'id_away': [], 'pwd_div': [], 'id_rec': []}
    pbar = tqdm(loader, desc='rrm-ep%d' % (epoch + 1), total=cfg.max_steps_per_epoch)

    for step, (img, _, landmarks, _) in enumerate(pbar):
        if step >= cfg.max_steps_per_epoch:
            break
        img = img.to(device)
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

        z_dec = fpe.decrypt(z_enc1, password=z_p1)
        rec0 = core.swap(anon1.detach(), z_dec)
        rec = rrm(anon1.detach(), rec0, z_dec)

        z_rec = core.latent_from_att(rec)
        loss_rec_id = (1 - F.cosine_similarity(z_rec, z_orig, dim=1)).mean() * cfg.lambda_rec_id
        loss_rec_l1 = F.l1_loss(rec, img_att) * cfg.lambda_rec_l1
        loss_rec_vgg = vgg_rec_loss(vgg, rec, img_att) * cfg.lambda_rec_vgg

        loss = (loss_toward + loss_away + loss_div
                + loss_rec_id + loss_rec_l1 + loss_rec_vgg)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(rrm.parameters()) + list(mapper.parameters()) + core.trainable_parameters(), 5.0)
        opt.step()

        stats['loss'].append(loss.item())
        stats['id_away'].append(F.cosine_similarity(z_a1, z_orig, dim=1).mean().item())
        stats['pwd_div'].append(cos_cross.mean().item())
        stats['id_rec'].append(F.cosine_similarity(z_rec, z_orig, dim=1).mean().item())
        pbar.set_postfix({
            'L': '%.2f' % loss.item(),
            'away': '%.3f' % stats['id_away'][-1],
            'div': '%.3f' % cos_cross.mean().item(),
            'rec': '%.3f' % stats['id_rec'][-1],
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
        'unfreeze_g_blocks': cfg.unfreeze_g_blocks,
        'stats': stats,
        'variant': 'chaos_simswap_rrm',
    }, path)
    print('  saved %s' % path)
    return path


def run_unified_eval(cfg, ckpt_path):
    py = sys.executable
    root = osp.dirname(osp.abspath(__file__))
    specs = [
        ('chaos_simswap_unified_std24', 'configs/val_standard24.txt', 0),
        ('chaos_simswap_unified_front20', 'configs/val_front20.txt', 0),
        ('chaos_simswap_unified_advisor5', 'configs/val_advisor5.txt', 0),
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
        ]
        print('>>> unified test:', tag)
        subprocess.run(cmd, cwd=root)


def main():
    cfg = TrainConfig()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    core = SimSwapTrainCore(cfg.simswap_root, unfreeze_g_blocks=cfg.unfreeze_g_blocks).to(device)
    mapper = PasswordLatentMapper().to(device)
    rrm = RecoveryRefinementModule().to(device)
    fpe = FormatPreservingEncryptor(identity_dim=512, password_dim=16, num_rounds=4).to(device)
    set_requires_grad(fpe, False)
    vgg = VGGFeatureExtractor(layers=['conv1_2', 'conv2_2']).to(device)

    load_init(core, mapper, cfg)

    opt = torch.optim.Adam([
        {'params': rrm.parameters(), 'lr': cfg.lr_rrm},
        {'params': mapper.parameters(), 'lr': cfg.lr_mapper},
        {'params': core.trainable_parameters(), 'lr': cfg.lr_g},
    ], betas=(0.5, 0.999))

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
