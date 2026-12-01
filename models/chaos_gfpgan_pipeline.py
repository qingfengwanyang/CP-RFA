#!/usr/bin/env python3
"""ChaosSimSwap v4 + GFPGAN post-refine (FIT-style fake/recon enhancement)."""

from __future__ import annotations

import dataclasses
from typing import Optional

import torch

from models.anon_bind import anon_crop_digest
from models.chaos_simswap_pipeline import (
    ChaosSimSwapConfig,
    ChaosSimSwapPipeline,
    RegisterResult,
    RecoverResult,
    bgr_crop_to_tensor,
    tensor_to_bgr_crop,
)
from models.gfpgan_refine import GfpGanRefiner
from models.recovery_sidecar import apply_sidecar, build_sidecar
from models.recovery_token import pack_recovery_token


@dataclasses.dataclass
class ChaosGfpGanConfig(ChaosSimSwapConfig):
    use_gfpgan: bool = True
    gfpgan_ckpt: str = ''
    gfpgan_root: str = ''
    gfpgan_blend: float = 1.0
    gfpgan_recover_on_raw_anon: bool = True


class ChaosGfpGanPipeline(ChaosSimSwapPipeline):
    """SimSwap + FPE + sidecar, with GFPGAN on anon/rec0 outputs (swap still on raw anon)."""

    def __init__(self, config: ChaosGfpGanConfig, device=None, engine=None):
        super().__init__(config, device=device, engine=engine)
        self.gfp_cfg = config
        self.refiner = None
        if config.use_gfpgan:
            self.refiner = GfpGanRefiner(
                model_path=config.gfpgan_ckpt or None,
                gfpgan_root=config.gfpgan_root or None,
                device=self.device,
                blend_weight=config.gfpgan_blend,
            )

    def _refine_bgr(self, crop_bgr):
        if self.refiner is None:
            return crop_bgr
        return self.refiner.refine_bgr(crop_bgr)

    @torch.no_grad()
    def register_from_path(self, orig_path, password, slug):
        engine = self._get_engine()
        orig_crop, _, _ = engine.extract_align_crop(orig_path)
        return self.register_from_crop(orig_crop, password, slug, engine=engine)

    @torch.no_grad()
    def register_from_path_with_crop(self, orig_crop, password, slug):
        return self.register_from_crop(orig_crop, password, slug)

    @torch.no_grad()
    def register_from_crop(self, orig_crop, password, slug, engine=None):
        engine = engine or self._get_engine()
        z_orig = engine.latent_from_crop_bgr(orig_crop)
        enc_stats = engine.extract_shallow_stats(orig_crop)

        if password.dim() == 1:
            password = password.unsqueeze(0)

        z_enc, _ = self.fpe.encrypt(z_orig, password)
        z_swap = self.mapper(z_enc, password)
        anon_raw = engine.swap_latent_on_crop_bgr(z_swap, orig_crop)
        anon_crop = self._refine_bgr(anon_raw)

        z_dec = self.fpe.decrypt(z_enc, password=password)
        anon_for_rec = anon_raw if self.gfp_cfg.gfpgan_recover_on_raw_anon else anon_crop
        rec0_raw = engine.swap_latent_on_crop_bgr(z_dec, anon_for_rec)
        rec0_crop = self._refine_bgr(rec0_raw)

        orig_t = bgr_crop_to_tensor(orig_crop, self.device, self.cfg.crop_size)
        rec0_t = bgr_crop_to_tensor(rec0_crop, self.device, self.cfg.crop_size)
        sidecar = build_sidecar(orig_t, rec0_t, enc_stats)
        bind_digest = anon_crop_digest(anon_crop, self.cfg.crop_size)
        token = pack_recovery_token(
            slug, z_enc[0], sidecar, password[0],
            anon_bind_digest=bind_digest,
            version=self.cfg.token_version,
        )

        rec_t = apply_sidecar(
            rec0_t, sidecar,
            out_size=self.cfg.crop_size,
            color_weight=self.cfg.sidecar_color_weight,
        )
        rec_crop = tensor_to_bgr_crop(rec_t)

        id_anon = torch.cosine_similarity(
            z_orig, engine.latent_from_crop_bgr(anon_crop)).item()
        id_rec0 = torch.cosine_similarity(
            z_orig, engine.latent_from_crop_bgr(rec0_crop)).item()
        id_rec = torch.cosine_similarity(
            z_orig, engine.latent_from_crop_bgr(rec_crop)).item()
        dec_err = (z_dec - z_orig).abs().mean().item()

        return RegisterResult(
            slug=slug,
            token=token,
            anon_crop_bgr=anon_crop,
            rec0_crop_bgr=rec0_crop,
            rec_crop_bgr=rec_crop,
            z_orig=z_orig,
            z_enc=z_enc,
            id_anon=id_anon,
            id_rec0=id_rec0,
            id_rec=id_rec,
            decrypt_mae=dec_err,
        )

    @torch.no_grad()
    def recover_from_token(
        self,
        anon_crop_bgr,
        token,
        password,
        z_orig_ref: Optional[torch.Tensor] = None,
        enforce_anon_bind: Optional[bool] = None,
    ) -> RecoverResult:
        from models.recovery_token import (
            AnonBindMismatchError, TokenFormatError, is_recovery_token, unpack_recovery_token,
        )
        from models.anon_bind import verify_anon_bind

        if not is_recovery_token(token):
            raise ValueError('ChaosGfpGanPipeline requires FIT-CHAOS-2/3 token')
        engine = self._get_engine()
        if password.dim() == 1:
            password = password.unsqueeze(0)

        check_bind = self.cfg.enforce_anon_bind if enforce_anon_bind is None else enforce_anon_bind
        try:
            _, z_enc_q, sidecar, bind_digest = unpack_recovery_token(token, password[0])
        except ValueError as e:
            raise TokenFormatError(str(e)) from e

        if bind_digest is not None and check_bind:
            if not verify_anon_bind(anon_crop_bgr, bind_digest, self.cfg.crop_size):
                raise AnonBindMismatchError('anonymous crop does not match token binding digest')

        z_enc_q = z_enc_q.to(self.device).unsqueeze(0)
        z_dec = self.fpe.decrypt(z_enc_q, password=password)

        # Token binds refined anon; SimSwap invert uses refined anon by default at recover time.
        rec0_raw = engine.swap_latent_on_crop_bgr(z_dec, anon_crop_bgr)
        rec0_crop = self._refine_bgr(rec0_raw)
        rec0_t = bgr_crop_to_tensor(rec0_crop, self.device, self.cfg.crop_size)
        rec_t = apply_sidecar(
            rec0_t, sidecar,
            out_size=self.cfg.crop_size,
            color_weight=self.cfg.sidecar_color_weight,
        )
        rec_crop = tensor_to_bgr_crop(rec_t)

        if z_orig_ref is not None:
            id_rec0 = torch.cosine_similarity(
                z_orig_ref, engine.latent_from_crop_bgr(rec0_crop)).item()
            id_rec = torch.cosine_similarity(
                z_orig_ref, engine.latent_from_crop_bgr(rec_crop)).item()
        else:
            id_rec0 = id_rec = 0.0

        return RecoverResult(
            rec0_crop_bgr=rec0_crop,
            rec_crop_bgr=rec_crop,
            z_dec=z_dec,
            id_rec0=id_rec0,
            id_rec=id_rec,
        )
