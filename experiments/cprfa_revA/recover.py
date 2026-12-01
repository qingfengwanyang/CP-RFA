"""Shared inverse and sidecar recovery. Does not modify the frozen pipeline."""

import numpy as np
import torch

from experiments.cprfa_revA.hsio_kdf import (
    apply_rule, dequantize_int16, derive_controls, invert_rule, password_tensor,
    quantize_int16,
)
from models.chaos_simswap_pipeline import bgr_crop_to_tensor, tensor_to_bgr_crop
from models.recovery_sidecar import apply_sidecar, sidecar_from_bytes


def invert_quantized(variant, z_q, secret, salt, fpe):
    """Invert an int16 identity code with the same rule that encrypted it."""
    controls = derive_controls(variant, secret, salt)
    device = next(fpe.parameters()).device
    if variant in ('K0', 'K1'):
        password = password_tensor(controls['hsio'], device)
        if not torch.is_tensor(z_q):
            z_q = torch.tensor(np.asarray(z_q, np.float32), device=device)
        z_q = z_q.to(device)
        if z_q.dim() == 1:
            z_q = z_q.view(1, -1)
        return fpe.decrypt(z_q, password=password), controls
    values = z_q.detach().cpu().numpy().reshape(-1) if torch.is_tensor(z_q) else np.asarray(z_q, np.float32)
    restored = invert_rule(values, controls['rounds'])
    return restored, controls


def encrypt_feature(variant, z_orig, secret, salt, fpe):
    controls = derive_controls(variant, secret, salt)
    if variant in ('K0', 'K1'):
        password = password_tensor(controls['hsio'], z_orig.device)
        encrypted, _ = fpe.encrypt(z_orig, password)
        decrypted = fpe.decrypt(encrypted, password=password)
        flat = encrypted.detach().float().cpu().numpy().reshape(-1)
        quantized = torch.tensor(
            dequantize_int16(quantize_int16(flat)), dtype=z_orig.dtype, device=z_orig.device).view_as(z_orig)
        decrypted_q = fpe.decrypt(quantized, password=password)
        return encrypted, decrypted, decrypted_q, controls
    flat = z_orig.detach().float().cpu().numpy().reshape(-1)
    encrypted_np = apply_rule(flat, controls['rounds'])
    decrypted_np = invert_rule(encrypted_np, controls['rounds'])
    decrypted_q_np = invert_rule(dequantize_int16(quantize_int16(encrypted_np)), controls['rounds'])
    encrypted = torch.tensor(encrypted_np, dtype=z_orig.dtype, device=z_orig.device).view_as(z_orig)
    decrypted = torch.tensor(decrypted_np, dtype=z_orig.dtype, device=z_orig.device).view_as(z_orig)
    decrypted_q = torch.tensor(decrypted_q_np, dtype=z_orig.dtype, device=z_orig.device).view_as(z_orig)
    return encrypted, decrypted, decrypted_q, controls


def render_recovery(engine, z_dec, anon_bgr, sidecar_bytes, device, crop_size):
    if not torch.is_tensor(z_dec):
        z_dec = torch.tensor(z_dec, dtype=torch.float32, device=device).view(1, -1)
    rec0 = engine.swap_latent_on_crop_bgr(z_dec, anon_bgr)
    rec0_t = bgr_crop_to_tensor(rec0, device, crop_size)
    sidecar = sidecar_bytes if not isinstance(sidecar_bytes, (bytes, bytearray)) else sidecar_from_bytes(sidecar_bytes)
    rec_t = apply_sidecar(rec0_t, sidecar, out_size=crop_size, color_weight=0.35)
    return rec0, tensor_to_bgr_crop(rec_t)
