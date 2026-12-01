"""Image I/O and comparison figures for eval."""

import math
import os
import os.path as osp

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms


def bgr_to_tensor224(bgr, device, crop_size=224):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    if pil.size != (crop_size, crop_size):
        pil = pil.resize((crop_size, crop_size), Image.BICUBIC)
    return transforms.ToTensor()(pil).unsqueeze(0).to(device)


def tensor224_to_bgr(t):
    t = t.detach().clamp(0, 1)[0].cpu()
    arr = (t.permute(1, 2, 0).numpy() * 255).astype('uint8')
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bgr_to_pil_crop(bgr, size=128):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).resize((size, size), Image.BICUBIC)


def panel_from_recovery_png(path, panel_idx):
    """Extract one face panel from save_row() recovery.png (128² tiles, 34px header)."""
    im = Image.open(path).convert('RGB')
    w, total_h = im.size
    header_h = 34
    panel_h = total_h - header_h
    if panel_h <= 0:
        header_h = 0
        panel_h = total_h
    ncol = max(1, w // panel_h)
    pw = panel_h
    idx = min(max(panel_idx, 0), ncol - 1)
    return im.crop((idx * pw, header_h, (idx + 1) * pw, header_h + panel_h))


def recovery_panel_bgr(path, panel_idx, out_size=224):
    pil = panel_from_recovery_png(path, panel_idx)
    w, h = pil.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    pil = pil.crop((left, top, left + side, top + side))
    if pil.size != (out_size, out_size):
        pil = pil.resize((out_size, out_size), Image.BICUBIC)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def save_row(pil_images, path, labels, caption=''):
    w, h = pil_images[0].size
    lh, ch = 20, 14 if caption else 0
    canvas = Image.new('RGB', (w * len(pil_images), h + lh + ch), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 11)
        fs = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 9)
    except OSError:
        font = fs = ImageFont.load_default()
    if caption:
        draw.text((4, 2), caption, fill=(60, 60, 60), font=fs)
    for i, (p, lb) in enumerate(zip(pil_images, labels)):
        canvas.paste(p, (i * w, ch + lh))
        draw.text((i * w + 4, ch + 2), lb, fill=(0, 0, 0), font=font)
    os.makedirs(osp.dirname(osp.abspath(path)) or '.', exist_ok=True)
    canvas.save(path)


# Default resolution for official LPIPS in eval (Alex v0.1, range [0, 1]).
LPIPS_CROP_SIZE = 224


def vgg_lpips(vgg, img_a, img_b, device):
    """Legacy training helper: unweighted VGG feature MSE sum (NOT official LPIPS)."""
    to_t = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])
    ta = to_t(img_a).unsqueeze(0).to(device) * 2 - 1
    tb = to_t(img_b).unsqueeze(0).to(device) * 2 - 1
    if ta.is_cuda and not next(vgg.parameters()).is_cuda:
        vgg = vgg.to(device)
    with torch.no_grad():
        fa = vgg(ta)
        fb = vgg(tb)
        s = 0.0
        for k in fa:
            s += (fa[k] - fb[k]).pow(2).mean().item()
    return s


def tensor_psnr(a, b, max_val=1.0):
    """PSNR on [0,1] tensors, shape (1,3,H,W)."""
    mse = F.mse_loss(a, b).item()
    if mse <= 1e-10:
        return 99.0
    return 10.0 * math.log10((max_val ** 2) / mse)


def _gaussian_window(window_size, sigma, channel, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    win = (g.unsqueeze(1) @ g.unsqueeze(0)).expand(channel, 1, window_size, window_size)
    return win


def tensor_ssim(a, b, window_size=11, sigma=1.5):
    """SSIM on [0,1] tensors (1,3,H,W)."""
    c = a.size(1)
    device, dtype = a.device, a.dtype
    win = _gaussian_window(window_size, sigma, c, device, dtype)

    def _filter(x):
        return F.conv2d(x, win, padding=window_size // 2, groups=c)

    mu_a, mu_b = _filter(a), _filter(b)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    sigma_a2 = _filter(a * a) - mu_a2
    sigma_b2 = _filter(b * b) - mu_b2
    sigma_ab = _filter(a * b) - mu_ab
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu_ab + c1) * (2 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    return (num / den).mean().item()


_lpips_official = None


def get_official_lpips(device):
    """Lazy-load official LPIPS (Alex, v0.1) — values in [0, 1], lower is better."""
    global _lpips_official
    if _lpips_official is None:
        import lpips
        _lpips_official = lpips.LPIPS(net='alex').to(device)
        _lpips_official.eval()
    elif next(_lpips_official.parameters()).device != device:
        _lpips_official = _lpips_official.to(device)
    return _lpips_official


def official_lpips(loss_fn, tensor_a, tensor_b):
    """Perceptual distance on [0,1] NCHW tensors; returns scalar in [0, 1]."""
    with torch.no_grad():
        return loss_fn(tensor_a * 2 - 1, tensor_b * 2 - 1).item()


def pair_metrics_official(orig_bgr, other_bgr, device, crop_size=224):
    """L1 and official LPIPS between two aligned BGR crops."""
    orig_t = bgr_to_tensor224(orig_bgr, device, crop_size)
    other_t = bgr_to_tensor224(other_bgr, device, crop_size)
    lp_fn = get_official_lpips(device)
    return {
        'l1': F.l1_loss(other_t, orig_t).item(),
        'lpips': official_lpips(lp_fn, orig_t, other_t),
    }


def image_pair_metrics(orig_bgr, other_bgr, device, lpips_crop_size=LPIPS_CROP_SIZE):
    """L1 + official LPIPS between aligned BGR face crops."""
    return pair_metrics_official(orig_bgr, other_bgr, device, lpips_crop_size)


def recovery_image_metrics(orig_t, rec_t, device, orig_bgr=None, rec_bgr=None,
                           lpips_crop_size=LPIPS_CROP_SIZE):
    """L1 / official LPIPS / PSNR / SSIM for rec vs orig."""
    if orig_bgr is None:
        orig_bgr = tensor224_to_bgr(orig_t)
    if rec_bgr is None:
        rec_bgr = tensor224_to_bgr(rec_t)
    pair = pair_metrics_official(orig_bgr, rec_bgr, device, lpips_crop_size)
    return {
        'l1_rec_orig': F.l1_loss(rec_t, orig_t).item(),
        'lpips_rec': pair['lpips'],
        'psnr_rec': tensor_psnr(rec_t, orig_t),
        'ssim_rec': tensor_ssim(rec_t, orig_t),
    }
