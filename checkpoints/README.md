# Pretrained models and fixed parameters

This directory is a placeholder. Large assets are downloaded locally and are not
committed to the repository.

## Mapper checkpoint

- File: `mapper_ep5.pth.tar`
- SHA-256: `6edca8ca597414c9972b61584184c3755445f1f589bfb9d1ab01a4464a18ea64`
- Size: 221,525,496 bytes
- Note: mapper weights are the five-loss SimSwap-trained mapper. The deployed
  refinement is the Sidecar residual; the training-only recovery refinement
  module in the checkpoint is not used during deployment.

## HSIO rule table

- Files: `rules/rules_src.u16`, `rules/rules_sgn.i8`, `rules/RULES.json`
- `rules_src.u16` SHA-256: `3cb0127d40011e262e1161c767e11c9920353e39597896deec34c0b991849e27`
- `rules_sgn.i8` SHA-256: `c6c3030b6a4acb076ff56145eb1f3d1e4abfff0f2138b71ed6b360263b58a7a3`
- `RULES.json` SHA-256: `17e046b5c3a9c43103410aa60215b13a892f3d6561ebb3e56d467eb9f4e8cc04`
- Payload SHA-256 (in-memory layout): `5a3c1e09330b9539734eb9688c32d7bc7439e018d03268027921041c6ebf36d8`
- Pin SHA-256: `5a4fc8de4ee40bb2ae01513a037d7ff9698f14748d09449fb0c38be9181e77ac`
- The table is a public system parameter. Loading verifies the payload and pin
  hashes and aborts on mismatch.

## HyperSwap generator

- File: `hyperswap/hyperswap_1a_256.onnx`
- Source: [HyperSwap (FaceFusion Labs)](https://github.com/facefusion/facefusion-labs/tree/master/hyperswap)
- Not redistributed. Download from the upstream source and place it in
  `checkpoints/hyperswap/`.

## ArcFace encoder

- File: `arcface_checkpoint.tar` (from the SimSwap repository)
- Used as the frozen identity encoder. Not redistributed.

All third-party models retain their original licenses.
