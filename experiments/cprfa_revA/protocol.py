"""Pre-registered revision protocol. Image scores do not change these rules."""

SEED = 20261123
SECRET_BYTES = 32
N_HSIO = 10000
N_BOOT = 1000
FPE_SEED = 20261123

DEV_LFW = 8
CONFIRM_LFW = 16
DEV_OTHER = 8
CONFIRM_OTHER = 12

QUALIFY = {
    'hsio_max_abs': 1e-5,
    'hsio_cosine_min': 1.0 - 1e-6,
    'perm_legal_rate': 1.0,
    'id_anon_increase_max': 0.02,
    'lpips_anon_increase_max': 0.02,
    'id_rec_drop_max': 0.02,
    'psnr_drop_max_db': 1.0,
    'security_accept_max': 0.0,
}

# V2: largest thresholds with zero dev false accepts on other identities
# and on the other photo of the same identity. Both hashes must match.
# Quality numbers are not used to relax that rule.


def text():
    return {
        'seed': SEED,
        'secret_bytes': SECRET_BYTES,
        'hsio_trials': N_HSIO,
        'splits': {
            'lfw': 'sorted multi-photo identities, RNG choice, first DEV then CONFIRM, no shared identity',
            'casia': 'one photo per identity from val_casia_full, same RNG rule',
            'celeba': 'one file per row from val_celeba_full, same RNG rule',
            'rule': 'the confirmation split is not used to set perceptual thresholds or to change K/V',
        },
        'variants': {
            'K0': '16-bit ±1 control, original logistic HSIO and logistic XOR plus CRC-32. Historical baseline.',
            'K1': '256-bit secret, HKDF to the original 16-bit control and to an AES-256-GCM key. Same HSIO entry.',
            'K2': '256-bit secret. Separate HKDF outputs for a float64 logistic seed, the 16-bit mapper code, and AES-256-GCM. Four-round permute/flip kept.',
            'K3': 'K2 plus HMAC-SHA256 material mixed into the permutation scores and flip masks. Logistic still enters both.',
        },
        'bindings': {
            'V1': 'independent record: image id, token id, binding id, SHA-256, HMAC. Exact canvas only.',
            'V2': 'V1 plus 64-bit DCT pHash and a 256-bit DCT digest. Both must fall inside dev-frozen thresholds. Perceptual success is not strict authentication.',
            'V3': 'trusted registrar signs exact canvases for PNG, JPEG Q95/Q90/Q85/Q75, WebP, and two rescales.',
            'V4': 'not started unless V1-V3 leave no qualified JPEG path',
        },
        'token_aad': 'version, token id, binding id, image id. The image hash is not in the token.',
        'qualify': QUALIFY,
        'weights': 'frozen ep5 mapper and HyperSwap. This package does not write those checkpoints.',
        'recovery': 'HSIO inverse, second HyperSwap, original sidecar. B6 is not used.',
    }
