# Training

This directory contains the training scripts that produced the deployed mapper.

## Environment

These scripts run inside the `face-identity-transformer-master` codebase. Copy
the files in this directory to that repository root (they import `datasets`,
`models.*` and `utils.util` from it). Training was performed with Python 3.11,
PyTorch 2.0.1+cu117, CUDA 11.7.

## Two-stage lineage

1. **Stage 1 — mapper training.** `main_train_chaos_simswap.py` trains the
   key-conditioned mapper together with the last three SimSwap bottleneck
   blocks under five losses (weights 4, 6, 8, 6, 2; diversity margin 0.35).
   - batch size 4, three epochs, at most 1500 steps per epoch;
   - mapper learning rate 2e-4, generator learning rate 5e-5;
   - Adam(0.5, 0.999); gradient clipping 5;
   - mapper offset scale α initialized to 0.15.
   - Output: `checkpoints/chaos_simswap_finetune/checkpoint_ep{1..3}.pth.tar`.

2. **Stage 2 — recovery refinement.** `main_train_chaos_simswap_rrm_v3.py`
   warm-starts from `chaos_simswap_finetune/checkpoint_ep3.pth.tar`, freezes the
   mapper and the generator, and trains the RecoveryRefinementModule.
   - Output: `checkpoints/chaos_simswap_rrm_v3/checkpoint_ep5.pth.tar` (deployed).

## Important notes

- During training, HSIO is emulated by `models/format_preserving_encryptor.py`
  (a format-preserving encryptor). Deployment instead uses the fixed HSIO rule
  table. The original training seed projection is not available for exact
  correspondence with the precomputed rules; this is a documented limitation.
- The deployed mapper weights come from Stage 1 (frozen in Stage 2). The
  training-only RecoveryRefinementModule is **not** used at deployment; the
  deployed refinement is the Sidecar residual.
- The old `train_hyperswap_mapper.py` at the repository root is the historical
  HyperSwap-proxy training script and is kept for reference only; it is not the
  paper training entry point.
