#!/usr/bin/env python3
"""
ChaosSimSwap RRM v2：冻结 G/Mapper，只训 RRM，专注重建。

管线对齐：
  训练/推理均在 224×[0,1] 张量上：anon → rec0=G(anon,z_dec) → rec=RRM(anon,rec0,z_dec)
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

    epochs = 4
    max_steps_per_epoch = 2000
    lr_rrm = 1.5e-4

    lambda_rec_id = 12.0
    lambda_rec_l1 = 8.0
    lambda_rec_vgg = 1.5
    lambda_rec_vs_rec0 = 2.0

    ckpt_dir = 'checkpoints/chaos_simswap_rrm_v2'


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


def train_epoch(core, mapper, rrm, fpe, vgg, loader, opt, cfg, epoch, device):
    rrm.train()
    stats = {'loss': [], 'id_rec': [], 'id_rec0': [], 'vgg_ratio': []}
    pbar = tqdm(loader, desc='rrm2-ep%d' % (epoch + 1), total=cfg.max_steps_per_epoch)

    for step, (img, _, landmarks, _) in enumerate(pbar):
        if step >= cfg.max_steps_per_epoch:
            break
        img = img.to(device)
        img_att = core.img_att_from_normed(img)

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
            id_rec0 = F.cosine_similarity(z_rec0, z_orig, dim=1).mean()
            vgg_base = vgg_rec_loss(vgg, rec0, img_att)

        rec = rrm(anon, rec0, z_dec)
        z_rec = core.latent_from_att(rec)
        id_rec = F.cosine_similarity(z_rec, z_orig, dim=1).mean()

        loss_id = (1 - id_rec) * cfg.lambda_rec_id
        loss_l1 = F.l1_loss(rec, img_att) * cfg.lambda_rec_l1
        vgg_rec = vgg_rec_loss(vgg, rec, img_att)
        vgg_ratio = vgg_rec / (vgg_base.detach() + 1e-4)
        loss_vgg = vgg_ratio * cfg.lambda_rec_vgg
        loss_vs_rec0 = F.relu(vgg_rec - vgg_base.detach()) * cfg.lambda_rec_vs_rec0

        loss = loss_id + loss_l1 + loss_vgg + loss_vs_rec0
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rrm.parameters(), 3.0)
        opt.step()

        stats['loss'].append(loss.item())
        stats['id_rec'].append(id_rec.item())
        stats['id_rec0'].append(id_rec0.item())
        stats['vgg_ratio'].append(vgg_ratio.item())
        pbar.set_postfix({
            'L': '%.2f' % loss.item(),
            'r0': '%.3f' % id_rec0.item(),
            'rec': '%.3f' % id_rec.item(),
            'vr': '%.2f' % vgg_ratio.item(),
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
        'variant': 'chaos_simswap_rrm_v2_frozen_g',
    }, path)
    print('  saved %s' % path)
    return path


def run_unified_eval(cfg, ckpt_path):
    py = sys.executable
    root = osp.dirname(osp.abspath(__file__))
    specs = [
        ('chaos_simswap_unified_std24_v2', 'configs/val_standard24.txt', 0),
        ('chaos_simswap_unified_front20_v2', 'configs/val_front20.txt', 0),
        ('chaos_simswap_unified_advisor5_v2', 'configs/val_advisor5.txt', 0),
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

    core = SimSwapTrainCore(cfg.simswap_root, unfreeze_g_blocks=0).to(device)
    mapper = PasswordLatentMapper().to(device)
    rrm = RecoveryRefinementModule().to(device)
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
