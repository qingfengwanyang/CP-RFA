# CP-RFA

**Official implementation of**

> **CP-RFA: Chaos-driven key-controlled reversible face anonymization**<br>
> Chen Yang, Rong Chen*, Shuyuan Lin, Gencheng Wang, Zhangyang Cong<br>
> School of Cyberspace Security, Xizang Minzu University; Jinan University

## Overview

CP-RFA is a reversible face anonymization framework. It releases a face whose
identity is rewritten under a random 256-bit master key, while an authorized
party can later restore the original identity using the key and the recovery
credentials. The public image keeps the original pose, expression and
background, and the original face is not required after registration.

## Abstract

With the widespread use of social media, protecting facial privacy has become
increasingly important. Reversible face anonymization aims to conceal identity
in publicly released facial images while enabling authorized recovery. However,
existing methods still face challenges in suppressing residual identity
information, establishing secure binding between recovery credentials and
anonymized images, and balancing identity concealment with recovery fidelity.
To address these challenges, we propose CP-RFA, a chaos-driven key-controlled
framework for reversible face anonymization. Specifically, a hypersphere
signed-permutation identity operator (HSIO) employs rules derived from a
logistic chaotic map to perform norm-preserving and analytically reversible
transformations of facial identity features. A key-conditioned mapper further
adjusts the transformed features to guide anonymized face generation. During
authorized recovery, the mapper is bypassed, and the original identity features
are recovered up to quantization error through analytical inversion of HSIO. A
shared generator produces an initial reconstruction, which is further refined
using Sidecar residual information. Furthermore, AnonBind protects recovery
information through authenticated encryption, while an independent digitally
signed binding mechanism rejects mismatched image–token pairs before recovery.
Experiments on 400 facial images from 200 identities in LFW show that CP-RFA
achieves mean ArcFace cosine similarities of 0.1468 and 0.9522 for anonymization
and recovery, respectively, with a recovery PSNR of 39.25 dB and SSIM of 0.9751.

## Framework

<p align="center">
  <img src="docs/framework.png" width="100%"/>
</p>
<p align="center"><em>Fig. 1. Overview of the proposed CP-RFA framework.</em></p>

<p align="center">
  <img src="docs/hsio.png" width="100%"/>
</p>
<p align="center"><em>Fig. 2. Principle of the hypersphere signed-permutation identity operator (HSIO).</em></p>

## Security protocol

The anonymization phase:

1. Extracts the ℓ2-normalized identity feature `z_orig` with a frozen ArcFace encoder.
2. Derives, from a fresh 128-bit salt `s` and the 256-bit master key `K`, a 16-bit
   control code `c` and an independent 256-bit AEAD key `K_AEAD` via HKDF-SHA256.
3. Applies the fixed HSIO rule table (`c` selects the rule) and a key-conditioned
   mapper `M`, then the frozen HyperSwap generator `G` to produce `I_anon`.
4. Constructs the recovery payload: quantized transformed feature + 64×64 Sidecar
   residual, protected by AES-256-GCM, packed into token `T`.
5. Signs the registered anonymous-image SHA-256 digest set and credential IDs with
   an independent Ed25519 key to produce the binding record `B`.

The recovery phase runs three complementary checks before any generator
inference — image binding, token authentication, and token ID matching. Only when
all pass is the payload released; otherwise recovery aborts. The mapper is
bypassed, HSIO is analytically inverted, and the Sidecar residual refines the
initial reconstruction.

> HSIO is a control-dependent reversible identity transformation, not a
> cryptographic primitive. Confidentiality and integrity of recovery information
> are provided by AES-256-GCM; image–token binding is provided by SHA-256 and
> Ed25519.

## Installation

Python 3.11 is recommended. A GPU is recommended but CPU-only HyperSwap inference
is supported.

```bash
git clone https://github.com/qingfengwanyang/CP-RFA.git
cd CP-RFA
pip install -r requirements.txt
```

CPU-only installation installs `onnxruntime`; the GPU installation uses a CUDA
provider build. Do not install both ONNX Runtime packages into the same
environment. See `requirements.txt` for the split.

## Pretrained models

| File | Source | Notes |
|------|--------|--------|
| Mapper checkpoint (rrm_v3 ep5) | released separately | Frozen mapper; deployment bypasses the mapper during recovery |
| `hyperswap_1a_256.onnx` | [HyperSwap (FaceFusion Labs)](https://github.com/facefusion/facefusion-labs/tree/master/hyperswap) | Third-party generator, not redistributed |
| ArcFace encoder | SimSwap `arcface_checkpoint.tar` | Frozen identity encoder |
| HSIO rule table | released separately | Fixed public parameter, 65,536 entries / 61,286 distinct rules, ~96 MiB |

The fixed rule table and mapper checkpoint are large assets; see
`checkpoints/README.md` for exact hashes and download instructions. Loading
verifies the rule-table payload and pin hashes and aborts on mismatch.

## Quick start

```bash
python demo.py --image /path/to/face.jpg --out runs/demo
```

Outputs in `runs/demo/`:

| File | Description |
|------|-------------|
| `anon.png` | Public anonymized image |
| `recovery.token` | Encrypted recovery token `T` |
| `binding.json` | Signed binding record `B` |
| `rec0.png`, `rec.png` | Initial and Sidecar-refined authorized recovery (debug/eval only) |

The master key and the signing key pair are generated from the operating-system
CSPRNG and are never printed to the log.

## Authorized recovery

Recovery runs in an independent process and requires only the anonymized image,
`recovery.token`, the binding record, the master key, the trusted public key and
the public model assets. The original image and the original identity feature are
**not** required.

## Training

The mapper is trained with a differentiable SimSwap backbone. The mapper and the
last three generator bottleneck blocks are optimized under five losses
(weights 4, 6, 8, 6, 2; diversity margin 0.35). Training uses batch size 4, three
epochs, at most 1500 steps per epoch, mapper learning rate 2e-4 and generator
learning rate 5e-5, Adam(0.5, 0.999), and gradient clipping 5. The mapper offset
scale α is initialized to 0.15 and reaches about 0.3283 in the deployed
checkpoint.

Deployment freezes the trained mapper and uses the pretrained HyperSwap
generator; the fine-tuned SimSwap generator weights are not transferred to
HyperSwap. The original training seed projection is not available for exact
correspondence with the precomputed rules. The deployed refinement is the
Sidecar residual, not the training-only recovery refinement module. See
`training/README.md` for the exact two-stage training lineage and the
training-time format-preserving emulation note.

## Evaluation and reproducibility

- LFW: 400 images from 200 identities. CASIA-WebFace, CelebA-HQ and FFHQ use
  1000-image fixed lists. An 80-image / 40-identity LFW subset is used for
  ablation, Sidecar and storage comparisons.
- Completion: CASIA 996, LFW 400, CelebA-HQ 916, FFHQ 852; failed inputs remain
  in the denominator and are not assigned zero scores.
- Paired comparisons use the all-method common subsets (921 / 390 / 896 / 838).
- Metrics: ArcFace, FaceNet, AdaFace identity; LPIPS, PSNR, SSIM; cross-photo
  Rank-1; 6DRepNet pose, EmotiEffLib expression, BiSeNet regional fidelity,
  FID/KID.

See `docs/REPRODUCIBILITY.md` for the exact table-to-script mapping.

## Main results

LFW (identity-level means, 200 identities):

- Anonymous ArcFace cosine: **0.1468**
- Recovery ArcFace cosine: **0.9522**
- Recovery PSNR: **39.25 dB**
- Recovery SSIM: **0.9751**

Cross-recognizer results on LFW:

| Recognizer | Anon ID ↓ | Rec ID ↑ | Anon Rank-1 ↓ | Rec Rank-1 ↑ |
|---|---:|---:|---:|---:|
| ArcFace | 0.1468 | 0.9522 | 0.035 | 0.930 |
| FaceNet | 0.2378 | 0.9797 | 0.045 | 0.930 |
| AdaFace | 0.1118 | 0.9623 | 0.070 | 0.940 |

Auxiliary storage on the 80-image LFW subset averages 21,522 bytes for the
recovery token and binding record (fixed 64×64 Sidecar configuration).

## Limitations

- 3164 of 3400 planned inputs complete; the reported successful-image averages
  are conditional on detectable inputs.
- Cross-photo anonymous identification remains above chance; some individual
  faces retain high identity similarity.
- Binding uses exact registered-pixel digest matching, not arbitrary image-edit
  tolerance.
- The 65,536 HSIO control codes yield 61,286 distinct composite rules; the
  operator is not a cryptographic primitive.
- The historical training seed projection is unavailable, and the training and
  deployed control-vector scales differ.
- The 400-image FID/KID estimates are supplementary and are not used to claim
  comparative image-quality superiority.
- CP-RFA does not claim superiority over all anonymization or encrypted-original
  storage schemes.

## Citation

```bibtex
@article{cprfa,
  title   = {CP-RFA: Chaos-driven key-controlled reversible face anonymization},
  author  = {Chen Yang and Rong Chen and Shuyuan Lin and Gencheng Wang and Zhangyang Cong},
  year    = {2026}
}
```

## License and acknowledgements

See `LICENSE`. This work was supported by the Science and Technology Projects of
the Xizang Autonomous Region, China, under Grant XZ202601ZR0013. Third-party
models (HyperSwap, ArcFace, InsightFace) retain their original licenses.
