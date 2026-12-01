"""Independent image/token binding. The image hash is not inside the token."""

import hashlib
import hmac
import json

import cv2
import numpy as np

REGISTRAR_INFO = b'cprfa-binding-registrar-v1'


def sha256_canvas(bgr: np.ndarray) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return hashlib.sha256(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()).digest()


def _dct_bits(bgr: np.ndarray, size: int, keep: int) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    block = cv2.dct(small.astype(np.float32))[:keep, :keep]
    bits = (block > np.median(block)).astype(np.uint8).reshape(-1)
    return np.packbits(bits)


def phash64(bgr: np.ndarray) -> bytes:
    return _dct_bits(bgr, 32, 8).tobytes()


def dct256(bgr: np.ndarray) -> bytes:
    """256-bit DCT digest used in the role of a PDQ-style hash.

    The official PDQ package is not installed. This is not bit-compatible
    with ThreatExchange PDQ.
    """
    return _dct_bits(bgr, 64, 16).tobytes()


def hamming(left: bytes, right: bytes) -> int:
    return int(np.unpackbits(np.frombuffer(left, np.uint8) ^ np.frombuffer(right, np.uint8)).sum())


def registrar_key(secret: bytes) -> bytes:
    return hmac.new(secret, REGISTRAR_INFO, hashlib.sha256).digest()


def _canonical(record: dict) -> bytes:
    body = {key: record[key] for key in sorted(record) if key != 'mac'}
    return json.dumps(body, sort_keys=True, separators=(',', ':')).encode('utf-8')


def sign_record(record: dict, key: bytes) -> dict:
    signed = dict(record)
    signed.pop('mac', None)
    signed['mac'] = hmac.new(key, _canonical(signed), hashlib.sha256).hexdigest()
    return signed


def mac_ok(record: dict, key: bytes) -> bool:
    given = record.get('mac', '')
    trial = dict(record)
    trial.pop('mac', None)
    expected = hmac.new(key, _canonical(trial), hashlib.sha256).hexdigest()
    return hmac.compare_digest(given, expected)


def transforms(bgr: np.ndarray):
    """Decode each emitted file back to a 256 canvas. Order is fixed."""
    out = {'png': bgr}
    for quality in (95, 90, 85, 75):
        ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            continue
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        out['jpeg_q%d' % quality] = decoded
        out['jpeg_q%d_bytes' % quality] = buf.tobytes()
    ok, buf = cv2.imencode('.webp', bgr, [int(cv2.IMWRITE_WEBP_QUALITY), 80])
    if ok:
        out['webp_q80'] = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        out['webp_q80_bytes'] = buf.tobytes()
    for side, name in ((192, 'scale192'), (320, 'scale320')):
        small = cv2.resize(bgr, (side, side), interpolation=cv2.INTER_AREA)
        out[name] = cv2.resize(small, (256, 256), interpolation=cv2.INTER_LINEAR)
    return out


def frame_tamper(bgr: np.ndarray) -> np.ndarray:
    out = bgr.copy()
    out[:16, :, :] = np.clip(out[:16, :, :].astype(np.int16) + 48, 0, 255).astype(np.uint8)
    out[-16:, :, :] = np.clip(out[-16:, :, :].astype(np.int16) + 48, 0, 255).astype(np.uint8)
    return out


def center_tamper(bgr: np.ndarray) -> np.ndarray:
    out = bgr.copy()
    out[80:176, 80:176, :] = np.clip(
        out[80:176, 80:176, :].astype(np.int16) + 64, 0, 255).astype(np.uint8)
    return out


def make_record(scheme: str, image_id: str, token_id: str, binding_id: str,
                canvases: dict, key: bytes) -> dict:
    labels = ['png', 'jpeg_q95', 'jpeg_q90', 'jpeg_q85', 'jpeg_q75', 'webp_q80', 'scale192', 'scale320']
    variants = []
    for label in labels:
        canvas = canvases[label]
        item = {
            'label': label,
            'sha256': sha256_canvas(canvas).hex(),
            'phash': phash64(canvas).hex(),
            'dct256': dct256(canvas).hex(),
        }
        if scheme == 'V1':
            item = {'label': 'png', 'sha256': sha256_canvas(canvases['png']).hex()}
            variants = [item]
            break
        if scheme == 'V2' and label != 'png':
            continue
        variants.append(item)
    record = {
        'scheme': scheme,
        'version': 1,
        'image_id': image_id,
        'token_id': token_id,
        'binding_id': binding_id,
        'variants': variants,
    }
    return sign_record(record, key)


def classify(record: dict, canvas: np.ndarray, key: bytes, phash_max: int, dct_max: int):
    """Return strict_ok, perceptual_ok. Perceptual does not imply strict."""
    if not mac_ok(record, key):
        return False, False
    digest = sha256_canvas(canvas).hex()
    strict = any(item.get('sha256') == digest for item in record['variants'])
    if record['scheme'] == 'V1':
        return strict, False
    if record['scheme'] == 'V3':
        return strict, False
    reference = next(item for item in record['variants'] if item['label'] == 'png')
    perceptual = (
        hamming(bytes.fromhex(reference['phash']), phash64(canvas)) <= phash_max
        and hamming(bytes.fromhex(reference['dct256']), dct256(canvas)) <= dct_max
    )
    return strict, perceptual
