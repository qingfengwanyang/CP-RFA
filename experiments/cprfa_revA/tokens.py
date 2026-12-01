"""Revision tokens. K1–K3 are AES-256-GCM. K0 remains logistic XOR plus CRC."""

import base64
import os
import secrets
import struct
import zlib

import numpy as np
import torch

from experiments.cprfa_revA.hsio_kdf import dequantize_int16, hkdf, quantize_int16

MAGIC = 'REV-AEAD-1'
MAGIC_K0 = 'REV-CRC-0'
_AAD_VERSION = b'\x01'


def _b64(blob: bytes) -> str:
    return base64.urlsafe_b64encode(blob).decode('ascii').rstrip('=')


def _unb64(text: str) -> bytes:
    pad = '=' * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(text + pad)


def aad_bytes(image_id: str, token_id: bytes, binding_id: bytes) -> bytes:
    if len(token_id) != 16 or len(binding_id) != 16:
        raise ValueError('token id and binding id are 16 bytes')
    return _AAD_VERSION + token_id + binding_id + image_id.encode('utf-8')


def pack_modern(image_id, secret, salt, token_id, binding_id, z_values, sidecar: bytes, variant: str):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    info = {
        'K1': b'cprfa-k1-token-v1',
        'K2': b'cprfa-k2-token-v1',
        'K3': b'cprfa-k3-token-v1',
    }[variant]
    key = hkdf(secret, salt, info, 32)
    # A nonce derived only from token_id repeats whenever that id is reused
    # under the same HKDF salt. GCM then leaks the plaintext XOR. The nonce
    # is stored in the blob, so previously issued tokens still open.
    nonce = secrets.token_bytes(12)
    plain = quantize_int16(z_values).tobytes() + sidecar
    ct = AESGCM(key).encrypt(nonce, plain, aad_bytes(image_id, token_id, binding_id))
    blob = salt + token_id + binding_id + nonce + ct
    return '%s|%s|%s' % (MAGIC, image_id, _b64(blob))


def open_modern(token, secret, image_id, token_id, binding_id, variant: str):
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    try:
        magic, got_id, b64 = token.split('|')
    except ValueError as exc:
        raise ValueError('malformed token') from exc
    if magic != MAGIC or got_id != image_id:
        raise ValueError('token header mismatch')
    blob = _unb64(b64)
    salt, got_token, got_bind, nonce, ct = blob[:16], blob[16:32], blob[32:48], blob[48:60], blob[60:]
    if got_token != token_id or got_bind != binding_id:
        raise ValueError('token context mismatch')
    info = {
        'K1': b'cprfa-k1-token-v1',
        'K2': b'cprfa-k2-token-v1',
        'K3': b'cprfa-k3-token-v1',
    }[variant]
    try:
        plain = AESGCM(hkdf(secret, salt, info, 32)).decrypt(
            nonce, ct, aad_bytes(image_id, token_id, binding_id))
    except (InvalidTag, ValueError) as exc:
        raise ValueError('authentication failed') from exc
    z = dequantize_int16(np.frombuffer(plain[:1024], dtype=np.int16).copy())
    return z, plain[1024:], salt


def k0_keystream(fpe, password: torch.Tensor, length: int) -> bytes:
    import torch
    if password.dim() == 1:
        password = password.unsqueeze(0)
    with torch.no_grad():
        seed = fpe.seed_proj(password).mean(dim=-1, keepdim=True)
        seed = (seed.tanh() + 1.0) * 0.499 + 0.001
        chaos = fpe._logistic_map(seed, max((length + 3) // 4, 4))
        flat = chaos.reshape(-1)[:length]
        arr = (flat * 255.0).clamp(0, 255).to(torch.uint8).cpu().numpy()
    if arr.size < length:
        reps = int(np.ceil(length / max(arr.size, 1)))
        arr = np.tile(arr, reps)[:length]
    return arr.tobytes()


def pack_k0(image_id, fpe, password_tensor, z_values, sidecar: bytes):
    plain = quantize_int16(z_values).tobytes() + sidecar
    stream = k0_keystream(fpe, password_tensor, len(plain))
    body = bytes(a ^ b for a, b in zip(plain, stream))
    digest = '%08X' % (zlib.crc32(body) & 0xFFFFFFFF)
    return '%s|%s|%s|%s' % (MAGIC_K0, image_id, _b64(body), digest)


def open_k0(token, fpe, password_tensor):
    magic, image_id, b64, digest = token.split('|')
    if magic != MAGIC_K0:
        raise ValueError('not a K0 token')
    body = _unb64(b64)
    if '%08X' % (zlib.crc32(body) & 0xFFFFFFFF) != digest:
        raise ValueError('crc mismatch')
    stream = k0_keystream(fpe, password_tensor, len(body))
    plain = bytes(a ^ b for a, b in zip(body, stream))
    z = dequantize_int16(np.frombuffer(plain[:1024], dtype=np.int16).copy())
    return image_id, z, plain[1024:]


def new_id() -> bytes:
    return os.urandom(16)


def token_nbytes(token: str) -> int:
    return len(token.encode('utf-8'))
