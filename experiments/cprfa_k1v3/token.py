"""K1 tokens for the formal system.

Each encapsulation draws a fresh salt and a fresh nonce. The user secret is
32 bytes from the operating-system CSPRNG. HKDF info strings stay on K1.
"""

import base64
import secrets

import numpy as np

from experiments.cprfa_k1v3 import PROTOCOL
from experiments.cprfa_revA.hsio_kdf import dequantize_int16, hkdf, quantize_int16

MAGIC = 'K1V3-AEAD-1'
INFO_CONTROL = b'cprfa-k1-control-v1'
INFO_TOKEN = b'cprfa-k1-token-v1'


def new_master_key() -> bytes:
    return secrets.token_bytes(32)


def control_code(secret: bytes, salt: bytes) -> int:
    if len(secret) != 32:
        raise ValueError('master key is 32 bytes from the CSPRNG')
    raw = hkdf(secret, salt, INFO_CONTROL, 2)
    return int.from_bytes(raw, 'big')


def token_key(secret: bytes, salt: bytes) -> bytes:
    if len(secret) != 32:
        raise ValueError('master key is 32 bytes from the CSPRNG')
    return hkdf(secret, salt, INFO_TOKEN, 32)


def aad_bytes(image_id: str, token_id: bytes, binding_id: bytes) -> bytes:
    if len(token_id) != 16 or len(binding_id) != 16:
        raise ValueError('token id and binding id are 16 bytes')
    return PROTOCOL.encode('ascii') + b'\x00' + token_id + binding_id + image_id.encode('utf-8')


_B64_ALPHABET = set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_')


def _b64(blob: bytes) -> str:
    return base64.urlsafe_b64encode(blob).decode('ascii').rstrip('=')


def _unb64(text: str) -> bytes:
    """Reject a non-canonical encoding even when the decoded bytes would match."""
    if not text or any(character not in _B64_ALPHABET for character in text):
        raise ValueError('noncanonical base64')
    pad = '=' * ((4 - len(text) % 4) % 4)
    try:
        raw = base64.urlsafe_b64decode(text + pad)
    except Exception as exc:
        raise ValueError('noncanonical base64') from exc
    if _b64(raw) != text:
        raise ValueError('noncanonical base64')
    return raw


def pack_token(image_id, secret, z_values, sidecar: bytes, token_id=None, binding_id=None, salt=None):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    if len(secret) != 32:
        raise ValueError('master key is 32 bytes from the CSPRNG')
    salt = salt if salt is not None else secrets.token_bytes(16)
    token_id = token_id if token_id is not None else secrets.token_bytes(16)
    binding_id = binding_id if binding_id is not None else secrets.token_bytes(16)
    if len(salt) != 16 or len(token_id) != 16 or len(binding_id) != 16:
        raise ValueError('salt, token id and binding id are 16 bytes')
    nonce = secrets.token_bytes(12)
    plain = quantize_int16(np.asarray(z_values, np.float32).reshape(-1)).tobytes() + bytes(sidecar)
    ct = AESGCM(token_key(secret, salt)).encrypt(
        nonce, plain, aad_bytes(image_id, token_id, binding_id))
    blob = salt + token_id + binding_id + nonce + ct
    text = '%s|%s|%s' % (MAGIC, image_id, _b64(blob))
    return text, {
        'salt': salt, 'token_id': token_id, 'binding_id': binding_id, 'nonce': nonce,
        'control_code': control_code(secret, salt),
    }


def open_token(token, secret, image_id, token_id, binding_id):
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
    try:
        plain = AESGCM(token_key(secret, salt)).decrypt(
            nonce, ct, aad_bytes(image_id, token_id, binding_id))
    except (InvalidTag, ValueError) as exc:
        raise ValueError('authentication failed') from exc
    z = dequantize_int16(np.frombuffer(plain[:1024], dtype=np.int16).copy())
    return z, plain[1024:], salt, nonce


def parse_public(token):
    magic, image_id, b64 = token.split('|')
    blob = _unb64(b64)
    return {
        'magic': magic,
        'image_id': image_id,
        'salt': blob[:16],
        'token_id': blob[16:32],
        'binding_id': blob[32:48],
        'nonce': blob[48:60],
    }
