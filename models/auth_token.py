#!/usr/bin/env python3
"""Official recovery token.

The user secret is at least 16 bytes. It is not the 16-dimensional control
code. HKDF-SHA256 derives two independent outputs:

  cprfa-token-v1    32-byte AES-GCM key
  cprfa-control-v1  16-bit code consumed by the frozen mapper and HSIO

The token stores a public salt and a 12-byte nonce. The anonymized-image
digest is associated data, not part of the encrypted body. A 16-byte per-image
value r_i is inside the authenticated plaintext. The frozen image model does
not apply r_i; it is recovered for the caller.
"""

import base64
import re
import secrets

import torch

from models.recovery_sidecar import SidecarData, sidecar_from_bytes, sidecar_to_bytes
from models.recovery_token_v2 import _dequantize_z, _quantize_z

MAGIC = 'FIT-AEAD-1'
MIN_SECRET_BYTES = 16
_SALT = 16
_NONCE = 12
_RI = 16
_INFO_TOKEN = b'cprfa-token-v1'
_INFO_CONTROL = b'cprfa-control-v1'


class SecretTooShort(ValueError):
    """Official setting rejects the old 16-bit password width."""


def require_secret(secret: bytes) -> bytes:
    if not isinstance(secret, (bytes, bytearray)):
        raise TypeError('official secret must be bytes, not a 16-dimensional code')
    secret = bytes(secret)
    if len(secret) < MIN_SECRET_BYTES:
        raise SecretTooShort(
            'official secret must be at least %d bytes' % MIN_SECRET_BYTES)
    return secret


def _hkdf(secret: bytes, salt: bytes, info: bytes, length: int) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    return HKDF(
        algorithm=hashes.SHA256(), length=length, salt=salt, info=info,
    ).derive(secret)


def token_key(secret: bytes, salt: bytes) -> bytes:
    return _hkdf(require_secret(secret), salt, _INFO_TOKEN, 32)


def control_password(secret: bytes, salt: bytes, device) -> torch.Tensor:
    """16-dimensional ±1 code. This is not the AES key."""
    raw = _hkdf(require_secret(secret), salt, _INFO_CONTROL, 2)
    bits = []
    for byte in raw:
        for shift in range(7, -1, -1):
            bits.append(1.0 if (byte >> shift) & 1 else -1.0)
    return torch.tensor(bits, dtype=torch.float32, device=device).view(1, 16)


def pack_authorized_token(image_id: str, z_enc: torch.Tensor, sidecar: SidecarData,
                          secret: bytes, anon_bind_digest: bytes,
                          salt: bytes = None, r_i: bytes = None,
                          nonce: bytes = None) -> str:
    secret = require_secret(secret)
    if len(anon_bind_digest) != 32:
        raise ValueError('bind digest must be 32 bytes')
    image_id = re.sub(r'[|\s]+', '_', str(image_id).strip())[:120]
    salt = salt or secrets.token_bytes(_SALT)
    r_i = r_i or secrets.token_bytes(_RI)
    nonce = nonce or secrets.token_bytes(_NONCE)
    if len(salt) != _SALT or len(r_i) != _RI or len(nonce) != _NONCE:
        raise ValueError('salt, r_i and nonce lengths are fixed')
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    plain = r_i + _quantize_z(z_enc) + sidecar_to_bytes(sidecar)
    aad = image_id.encode('utf-8') + anon_bind_digest
    ct = AESGCM(token_key(secret, salt)).encrypt(nonce, plain, aad)
    blob = salt + nonce + ct
    b64 = base64.urlsafe_b64encode(blob).decode('ascii').rstrip('=')
    return '%s|%s|%s' % (MAGIC, image_id, b64)


def unpack_authorized_token(token: str, secret: bytes, anon_bind_digest: bytes):
    """Return image_id, r_i, z_enc, sidecar. Digest mismatch fails authentication."""
    secret = require_secret(secret)
    parts = token.strip().split('|')
    if len(parts) != 3 or parts[0] != MAGIC:
        raise ValueError('invalid authorized token')
    image_id, b64 = parts[1], parts[2]
    pad = '=' * ((4 - len(b64) % 4) % 4)
    blob = base64.urlsafe_b64decode(b64 + pad)
    if len(blob) < _SALT + _NONCE + 16:
        raise ValueError('authorized token is truncated')
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, nonce, ct = blob[:_SALT], blob[_SALT:_SALT + _NONCE], blob[_SALT + _NONCE:]
    aad = image_id.encode('utf-8') + anon_bind_digest
    plain = AESGCM(token_key(secret, salt)).decrypt(nonce, ct, aad)
    r_i = plain[:_RI]
    z_enc = _dequantize_z(plain[_RI:_RI + 512 * 2])
    sidecar = sidecar_from_bytes(plain[_RI + 512 * 2:])
    return image_id, r_i, z_enc, sidecar, salt
