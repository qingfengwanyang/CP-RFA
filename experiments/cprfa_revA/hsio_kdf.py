"""Password derivation and HSIO rules for the revision study.

K0 and K1 call the existing FormatPreservingEncryptor. K2 and K3 keep the
four-round permute/flip structure but do not use its unstored linear map.
"""

import hashlib
import hmac
import struct

import numpy as np
import torch

from models.format_preserving_encryptor import FormatPreservingEncryptor

DIM = 512
ROUNDS = 4


def hkdf(secret: bytes, salt: bytes, info: bytes, length: int) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=salt, info=info).derive(secret)


def pm1_from_bytes(raw: bytes) -> np.ndarray:
    bits = []
    for byte in raw:
        for shift in range(7, -1, -1):
            bits.append(1.0 if (byte >> shift) & 1 else -1.0)
    return np.asarray(bits, np.float32)


def password_tensor(code: np.ndarray, device) -> torch.Tensor:
    return torch.tensor(code, dtype=torch.float32, device=device).view(1, 16)


def logistic_f64(seed: float, length: int) -> np.ndarray:
    x = float(seed)
    if not 0.0 < x < 1.0:
        x = min(max(x, 1e-16), 1.0 - 1e-16)
    out = np.empty(length, np.float64)
    for i in range(length):
        x = 4.0 * x * (1.0 - x)
        if x <= 0.0 or x >= 1.0:
            x = min(max(x, 1e-16), 1.0 - 1e-16)
        out[i] = x
    return out


def seed_from_bytes(raw: bytes) -> float:
    value = int.from_bytes(raw, 'little')
    return (value + 0.5) / float(2 ** 64)


def _permute(values: np.ndarray, scores: np.ndarray) -> np.ndarray:
    order = np.argsort(scores, kind='mergesort')
    return values[order], order.astype(np.int16)


def _invert_perm(values: np.ndarray, order: np.ndarray) -> np.ndarray:
    inverse = np.empty(values.shape[0], np.int64)
    inverse[order.astype(np.int64)] = np.arange(values.shape[0])
    return values[inverse]


def rule_k2(secret: bytes, salt: bytes, info: bytes = b'cprfa-k2-chaos-v1'):
    raw = hkdf(secret, salt, info, ROUNDS * 8)
    rounds = []
    for round_index in range(ROUNDS):
        seed = seed_from_bytes(raw[round_index * 8:(round_index + 1) * 8])
        sequence = logistic_f64(seed, DIM * 2)
        if round_index % 2 == 0:
            scores = sequence[:DIM] + 1e-7 * np.arange(DIM)
            rounds.append(('permute', np.argsort(scores, kind='mergesort').astype(np.int16)))
        else:
            mask = np.where(sequence[DIM:] > 0.5, -1.0, 1.0).astype(np.float32)
            rounds.append(('flip', mask))
    return rounds


def rule_k3(secret: bytes, salt: bytes):
    raw = hkdf(secret, salt, b'cprfa-k3-chaos-v1', ROUNDS * 8)
    material = hkdf(secret, salt, b'cprfa-k3-rule-v1', ROUNDS * DIM)
    rounds = []
    for round_index in range(ROUNDS):
        sequence = logistic_f64(seed_from_bytes(raw[round_index * 8:(round_index + 1) * 8]), DIM * 2)
        block = np.frombuffer(material[round_index * DIM:(round_index + 1) * DIM], dtype=np.uint8)
        if round_index % 2 == 0:
            scores = sequence[:DIM] + block.astype(np.float64) / 256.0
            rounds.append(('permute', np.argsort(scores, kind='mergesort').astype(np.int16)))
        else:
            logistic_flip = sequence[DIM:] > 0.5
            crypto_flip = (block & 1).astype(bool)
            sign = np.where(np.logical_xor(logistic_flip, crypto_flip), -1.0, 1.0)
            rounds.append(('flip', sign.astype(np.float32)))
    return rounds


def apply_rule(values: np.ndarray, rounds) -> np.ndarray:
    out = np.array(values, copy=True)
    for op, payload in rounds:
        if op == 'permute':
            out = out[payload.astype(np.int64)]
        else:
            out = out * payload
    return out


def invert_rule(values: np.ndarray, rounds) -> np.ndarray:
    out = np.array(values, copy=True)
    for op, payload in reversed(rounds):
        if op == 'permute':
            out = _invert_perm(out, payload)
        else:
            out = out * payload
    return out


def rule_digest(rounds) -> bytes:
    parts = []
    for op, payload in rounds:
        parts.append(op.encode('ascii'))
        parts.append(np.ascontiguousarray(payload).tobytes())
    return hashlib.sha256(b''.join(parts)).digest()


def permutation_legal(rounds) -> bool:
    for op, payload in rounds:
        if op != 'permute':
            continue
        if payload.shape != (DIM,) or set(payload.tolist()) != set(range(DIM)):
            return False
    return True


def composite_signed_permutation(rounds):
    """Four permute/flip rounds are exactly one signed permutation."""
    basis = np.arange(1, DIM + 1, dtype=np.float32)
    out = apply_rule(basis, rounds)
    source = np.rint(np.abs(out)).astype(np.int64) - 1
    signs = np.sign(out).astype(np.float32)
    return source, signs


def quantize_int16(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(np.float32), -1.5, 1.5)
    return np.rint(clipped * 10000.0).astype(np.int16)


def dequantize_int16(payload: np.ndarray) -> np.ndarray:
    return payload.astype(np.float32) / 10000.0


def derive_controls(variant: str, secret: bytes, salt: bytes):
    if variant == 'K0':
        code = pm1_from_bytes(secret[:2])
        return {'mapper': code, 'hsio': code, 'token_key': None}
    if variant == 'K1':
        code = pm1_from_bytes(hkdf(secret, salt, b'cprfa-k1-control-v1', 2))
        return {
            'mapper': code,
            'hsio': code,
            'token_key': hkdf(secret, salt, b'cprfa-k1-token-v1', 32),
        }
    if variant == 'K2':
        return {
            'mapper': pm1_from_bytes(hkdf(secret, salt, b'cprfa-k2-mapper-v1', 2)),
            'rounds': rule_k2(secret, salt),
            'token_key': hkdf(secret, salt, b'cprfa-k2-token-v1', 32),
        }
    if variant == 'K3':
        return {
            'mapper': pm1_from_bytes(hkdf(secret, salt, b'cprfa-k3-mapper-v1', 2)),
            'rounds': rule_k3(secret, salt),
            'token_key': hkdf(secret, salt, b'cprfa-k3-token-v1', 32),
        }
    raise KeyError(variant)


def make_fpe(device, state_path: str) -> FormatPreservingEncryptor:
    import os
    fpe = None
    if os.path.isfile(state_path):
        fpe = FormatPreservingEncryptor().to(device)
        fpe.load_state_dict(torch.load(state_path, map_location='cpu'))
    else:
        cpu_state = torch.get_rng_state()
        torch.manual_seed(20261123)
        fpe = FormatPreservingEncryptor().to(device)
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        torch.save(fpe.state_dict(), state_path)
        torch.set_rng_state(cpu_state)
    fpe.eval()
    for parameter in fpe.parameters():
        parameter.requires_grad = False
    return fpe


def fpe_roundtrip(fpe, features: torch.Tensor, password: torch.Tensor):
    encrypted, _ = fpe.encrypt(features, password)
    decrypted = fpe.decrypt(encrypted, password=password)
    quantized = dequantize_int16(quantize_int16(encrypted.detach().cpu().numpy()))
    restored = torch.tensor(quantized, dtype=features.dtype, device=features.device)
    decrypted_q = fpe.decrypt(restored, password=password)
    return encrypted, decrypted, decrypted_q
