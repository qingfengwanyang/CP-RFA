# Changelog

## Unreleased — paper-final-k1v3

### Changed

- Title: `password-controlled` → `key-controlled`.
- Security protocol: 16-bit password → 256-bit master key + 128-bit salt,
  HKDF-SHA256 derivation, AES-256-GCM recovery token, Ed25519 signed binding
  record, and triple verification before generator inference.
- Anonymization: fixed HSIO rule table lookup instead of runtime logistic /
  format-preserving encryption.
- Demo: recovery no longer requires the original image or original identity
  feature; keys are generated from the operating-system CSPRNG.
- Training entry point: SimSwap differentiable training (five losses) replaces
  the HyperSwap proxy training script.
- README: final title, abstract, protocol, training, results and limitations.

### Removed

- Old `checkpoints/mapper_best.pth.tar` (pre-K1+V3 mapper).
- Old 16-bit password module usage.
- Old "Journal of Information Security and Applications (under review)" status.
- Old headline numbers 0.047 / 0.958 / 37.75 dB / 19.8 KB.

### Added

- Cross-recognizer results (ArcFace / FaceNet / AdaFace).
- Main results (0.1468 / 0.9522 / 39.25 dB / 0.9751).
- Release documentation under `docs/`.

## 2026.09 (main)

- First public release of the CP-RFA code, mapper checkpoint, and documentation
  (pre-K1+V3).
