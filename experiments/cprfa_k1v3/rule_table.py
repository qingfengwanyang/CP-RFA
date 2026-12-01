"""Deterministic HSIO rules for the frozen CUDA seed_proj.

The table is the public map from each 16-bit control code to one signed
permutation. It is not a cryptographic secret. Loading it fails if the bytes
do not match the published SHA-256.
"""

import hashlib
import json
import os
import os.path as osp

import numpy as np
import torch

from experiments.cprfa_k1v3 import RULE_VERSION
from experiments.cprfa_revA.hsio_kdf import make_fpe, pm1_from_bytes

N_CODES = 65536
DIM = 512
ROUNDS = 4


def codes_to_password(codes: np.ndarray, device) -> torch.Tensor:
    codes = np.asarray(codes, np.uint16)
    raw = np.stack(((codes >> 8).astype(np.uint8), (codes & 255).astype(np.uint8)), axis=1)
    bits = np.unpackbits(raw, axis=1)
    values = np.where(bits > 0, 1.0, -1.0).astype(np.float32)
    return torch.tensor(values, dtype=torch.float32, device=device)


def compose_batch(fpe, passwords: torch.Tensor):
    """Final source index and sign of four CUDA rounds. out[i] = sign[i] * in[src[i]]."""
    batch = passwords.shape[0]
    src = np.broadcast_to(np.arange(DIM, dtype=np.uint16), (batch, DIM)).copy()
    sgn = np.ones((batch, DIM), np.int8)
    with torch.no_grad():
        for round_index in range(ROUNDS):
            perm, flip = fpe._generate_chaos_for_round(passwords, round_index)
            if round_index % 2 == 0:
                order = torch.argsort(perm, dim=1).detach().cpu().numpy().astype(np.uint16)
                src = np.take_along_axis(src, order, axis=1)
                sgn = np.take_along_axis(sgn, order, axis=1)
            else:
                mask = torch.where(flip > 0.5, -1, 1).to(torch.int8).detach().cpu().numpy()
                sgn = sgn * mask
    return src, sgn


def apply_rules(features: np.ndarray, codes: np.ndarray, src: np.ndarray, sgn: np.ndarray) -> np.ndarray:
    features = np.asarray(features, np.float32)
    if features.ndim == 1:
        features = features.reshape(1, -1)
    gathered = np.take_along_axis(features, src[codes].astype(np.int64), axis=1)
    return gathered * sgn[codes].astype(np.float32)


def invert_rules(features: np.ndarray, codes: np.ndarray, src: np.ndarray, sgn: np.ndarray) -> np.ndarray:
    features = np.asarray(features, np.float32)
    if features.ndim == 1:
        features = features.reshape(1, -1)
    restored = np.empty_like(features)
    signed = features * sgn[codes].astype(np.float32)
    np.put_along_axis(restored, src[codes].astype(np.int64), signed, axis=1)
    return restored


def payload_sha256(src: np.ndarray, sgn: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(src).tobytes())
    digest.update(np.ascontiguousarray(sgn).tobytes())
    return digest.hexdigest()


def build_table(fpe, batch=256):
    src = np.empty((N_CODES, DIM), np.uint16)
    sgn = np.empty((N_CODES, DIM), np.int8)
    device = next(fpe.parameters()).device
    for start in range(0, N_CODES, batch):
        codes = np.arange(start, min(start + batch, N_CODES), dtype=np.uint16)
        src[start:start + len(codes)], sgn[start:start + len(codes)] = compose_batch(
            fpe, codes_to_password(codes, device))
        if start % 4096 == 0:
            print('build', start, flush=True)
    return src, sgn


def save_table(directory, src, sgn, pin_sha256, extra):
    os.makedirs(directory, exist_ok=True)
    src_path = osp.join(directory, 'rules_src.u16')
    sgn_path = osp.join(directory, 'rules_sgn.i8')
    src.tofile(src_path)
    sgn.tofile(sgn_path)
    meta = {
        'rule_version': RULE_VERSION,
        'n_codes': N_CODES,
        'dim': DIM,
        'rounds': ROUNDS,
        'layout': 'out[i] = sgn[i] * in[src[i]]',
        'payload_sha256': payload_sha256(src, sgn),
        'pin_sha256': pin_sha256,
        'src_bytes': os.path.getsize(src_path),
        'sgn_bytes': os.path.getsize(sgn_path),
        'secret': False,
    }
    meta.update(extra)
    with open(osp.join(directory, 'RULES.json'), 'w') as handle:
        json.dump(meta, handle, indent=2)
    return meta


def load_table(directory):
    with open(osp.join(directory, 'RULES.json')) as handle:
        meta = json.load(handle)
    src = np.fromfile(osp.join(directory, 'rules_src.u16'), dtype=np.uint16).reshape(N_CODES, DIM)
    sgn = np.fromfile(osp.join(directory, 'rules_sgn.i8'), dtype=np.int8).reshape(N_CODES, DIM)
    digest = payload_sha256(src, sgn)
    if digest != meta['payload_sha256']:
        raise ValueError('rule table hash mismatch')
    if meta['rule_version'] != RULE_VERSION:
        raise ValueError('rule table version mismatch')
    return meta, src, sgn


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()
