# Repository audit: old release → K1+V3

Baseline: `main` @ `7ffffe31095d91e57f748d8d83a75408bf95c477` (old JISA version).

## What the old repository contained

| File | Old state | Action |
|---|---|---|
| `README.md` | "password-controlled", JISA "(under review)", 0.958 / 37.75 dB / 19.8 KB | Rewritten to final title, abstract, key-controlled protocol and corrected results |
| `demo.py` | 16-bit password via `utils.password.generate_code`; recovery needs `z_orig_ref` | Replaced by K1+V3 key + HKDF + AnonBind + Ed25519 demo (recovery independent of original features) |
| `train_hyperswap_mapper.py` | HyperSwap proxy-network training | Marked historical; SimSwap training scripts are the paper entry point |
| `models/format_preserving_encryptor.py` | Format-preserving encryption | Replaced by fixed HSIO rule table lookup |
| `models/recovery_token*.py`, `models/anon_bind.py` | Old token/AnonBind versions | Replaced by `experiments/cprfa_k1v3/token.py` + `registrar.py` |
| `utils/password.py` | 16-bit password generation | Replaced by 256-bit master key + 128-bit salt + HKDF-SHA256 |
| `checkpoints/mapper_best.pth.tar` (1.08 MB) | Old mapper | Removed; final mapper (221 MB, `mapper_ep5.pth.tar`) is released separately, not committed |
| `docs/framework.png`, `docs/qualitative.png` | Old figures | Replaced with final Fig. 1–Fig. 6 |
| `requirements.txt` | Minimal, `onnxruntime-gpu` + `onnxruntime` together | Updated with cryptography and CPU/GPU split |
| `LICENSE` | Present | Retained |

## Protocol changes

- Old: 16-bit password directly drives HSIO and token encryption.
- New: 256-bit master key `K` + 128-bit salt `s` → HKDF-SHA256 derives 16-bit
  control code `c` and 256-bit `K_AEAD`; AES-256-GCM protects the recovery
  payload; Ed25519 signed binding record `B` binds the anonymized image digests
  and credential IDs; recovery runs triple verification (image binding, token
  authentication, token ID matching) before any generator inference.

## Training changes

- Old: `train_hyperswap_mapper.py` (HyperSwap surrogate).
- New: `main_train_chaos_simswap.py` (five losses, SimSwap differentiable
  backbone, mapper + last 3 bottleneck blocks) warm-starts the deployed mapper;
  `main_train_chaos_simswap_rrm_v3.py` refines it and produces the deployed
  checkpoint. Deployment refinement is the Sidecar residual, not the
  training-only RRM module.

## Sensitive-asset check

- No private signing key, master key, token, SSH key, or API key is committed.
- The old committed `checkpoints/mapper_best.pth.tar` is an old mapper and is
  removed in this branch.
- Large third-party models (HyperSwap ONNX, InsightFace, ArcFace) are not
  committed; download instructions and hashes are provided in
  `checkpoints/README.md`.
- Private face images and evaluation outputs are excluded via `.gitignore`.

## Status

- Final code modules migrated: `experiments/cprfa_k1v3`, `experiments/cprfa_revA`,
  final `models/`, `scripts/hyperswap_engine.py` + `swap_engine.py` +
  `simswap_engine.py`, `utils/val.py` + `viz.py`.
- New `demo.py` implements the K1+V3 protocol (register / recover / keygen).
- Training scripts migrated under `training/` (SimSwap five-loss + RRM stage).
- README, figures, requirements and release docs updated.
- Remaining: evaluation-script copy for P6, GitHub push after author confirmation,
  and the large-asset hosting decision (mapper + rule table exceed the GitHub
  limit and are released separately).
