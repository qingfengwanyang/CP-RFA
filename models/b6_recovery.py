#!/usr/bin/env python3
"""B6 recovery: compressed residual against the public anonymized image.

The token does not carry the 1024-byte identity code or a second HyperSwap
input. Authentication runs before the residual is decoded. Reconstruction is
lossy wherever the fixed RS128 shift saturates.
"""

import base64
import hashlib
import hmac

import cv2
import numpy as np

from models.anon_bind import anon_crop_digest
from models.auth_token import MAGIC, token_key

SHIFT_TAG = b'RS128'
CODEC_IDS = {'jpeg': 1, 'webp': 2, 'jp2': 3}
CODEC_NAMES = {1: 'jpeg', 2: 'webp', 3: 'jp2'}
VERSION = 6


class B6AuthError(ValueError):
    """Token authentication failed. The residual was not decoded."""


def derive(secret: bytes, label: bytes) -> bytes:
    return hmac.new(secret, label, hashlib.sha256).digest()


def b6_token_length(image_id: str, body_len: int) -> int:
    blob = 16 + 12 + body_len + 16
    b64 = base64.urlsafe_b64encode(b'\x00' * blob).decode('ascii').rstrip('=')
    return len('%s|%s|%s' % (MAGIC, image_id, b64))


def pack_b6(image_id, secret, digest, codec, payload, salt, nonce):
    if codec not in CODEC_IDS:
        raise ValueError(codec)
    body = bytes([VERSION, CODEC_IDS[codec]]) + SHIFT_TAG + payload
    return _pack(image_id, secret, digest, body, salt, nonce), body


def _pack(image_id, secret, digest, body, salt, nonce):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    ct = AESGCM(token_key(secret, salt)).encrypt(
        nonce, body, image_id.encode('utf-8') + digest)
    blob = salt + nonce + ct
    b64 = base64.urlsafe_b64encode(blob).decode('ascii').rstrip('=')
    return '%s|%s|%s' % (MAGIC, image_id, b64)


def open_b6(token, secret, digest):
    """Authenticate first. Decoding is the caller's next step."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.exceptions import InvalidTag
    try:
        _, image_id, b64 = token.split('|')
    except ValueError as exc:
        raise B6AuthError('malformed token') from exc
    pad = '=' * ((4 - len(b64) % 4) % 4)
    try:
        blob = base64.urlsafe_b64decode(b64 + pad)
        salt, nonce, ct = blob[:16], blob[16:28], blob[28:]
        body = AESGCM(token_key(secret, salt)).decrypt(
            nonce, ct, image_id.encode('utf-8') + digest)
    except (InvalidTag, ValueError, IndexError) as exc:
        raise B6AuthError('authentication failed') from exc
    tag_end = 2 + len(SHIFT_TAG)
    if len(body) < tag_end or body[0] != VERSION or body[1] not in CODEC_NAMES:
        raise B6AuthError('unexpected B6 body')
    if body[2:tag_end] != SHIFT_TAG:
        raise B6AuthError('missing residual tag')
    return image_id, CODEC_NAMES[body[1]], body[tag_end:]


def decode_residual(codec, payload):
    ext = {'jpeg': '.jpg', 'webp': '.webp', 'jp2': '.jp2'}[codec]
    arr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    return arr


def apply_residual(anon_bgr, shifted):
    res = shifted.astype(np.int16) - 128
    return np.clip(anon_bgr.astype(np.int16) + res, 0, 255).astype(np.uint8)


def recover_b6(anon_bgr, token, secret, crop_size=256):
    digest = anon_crop_digest(anon_bgr, crop_size)
    _image_id, codec, payload = open_b6(token, secret, digest)
    shifted = decode_residual(codec, payload)
    if shifted is None:
        raise ValueError('residual codec payload did not decode')
    if shifted.shape[0] != anon_bgr.shape[0] or shifted.shape[1] != anon_bgr.shape[1]:
        shifted = cv2.resize(
            shifted, (anon_bgr.shape[1], anon_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    return apply_residual(anon_bgr, shifted)
