#!/usr/bin/env python3
"""CP-RFA (K1+V3) demo: key generation, anonymization, and authorized recovery.

Protocol cprfa-k1v3-1. This demo does NOT use the legacy 16-bit password path.
The master key and the Ed25519 signing key are generated from the OS CSPRNG.
The signing private key is kept in memory only; the master key is written to a
local file with restrictive permissions and is never printed to the log.

Commands:
  python demo.py register --image face.jpg --out runs/demo
  python demo.py recover  --out runs/demo
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import secrets
import sys

import cv2
import numpy as np
import torch

ROOT = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, ROOT)

from models.chaos_simswap_pipeline import ChaosSimSwapConfig, ChaosSimSwapPipeline, bgr_crop_to_tensor
from models.recovery_sidecar import build_sidecar, sidecar_to_bytes
from experiments.cprfa_k1v3.authority import load_authoritative_table
from experiments.cprfa_k1v3.registrar import RecoveryVerifier, generate_keypair, issue_record
from experiments.cprfa_k1v3.rule_table import apply_rules, invert_rules
from experiments.cprfa_k1v3.token import control_code, new_master_key, open_token, pack_token, parse_public
from experiments.cprfa_revA.hsio_kdf import password_tensor, pm1_from_bytes
from experiments.cprfa_revA.recover import render_recovery

MAGIC = 'cprfa-k1v3-1'


def parse_args():
    parser = argparse.ArgumentParser(description='CP-RFA (K1+V3) demo')
    parser.add_argument('command', choices=('register', 'recover', 'keygen'))
    parser.add_argument('--image', help='Input image with one visible face (register only)')
    parser.add_argument('--out', default='runs/demo', help='Output directory')
    parser.add_argument('--mapper_ckpt', default=osp.join(ROOT, 'checkpoints', 'mapper_ep5.pth.tar'))
    parser.add_argument('--rule-dir', default=osp.join(ROOT, 'checkpoints', 'rules'))
    parser.add_argument('--hyperswap_model', default=os.environ.get(
        'HYPERSWAP_MODEL', osp.join(ROOT, 'checkpoints', 'hyperswap', 'hyperswap_1a_256.onnx')))
    parser.add_argument('--insightface_root', default=os.environ.get(
        'INSIGHTFACE_ROOT', osp.join(ROOT, 'checkpoints', 'insightface')))
    parser.add_argument('--key-file', default=None, help='Master key file (32 bytes, hex). '
                        'register creates it if absent; recover reads it.')
    parser.add_argument('--no-simswap-stats', action='store_true',
                        help='Use placeholder shallow stats (recommended; deployed recovery ignores them)')
    return parser.parse_args()


def load_runtime(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = ChaosSimSwapConfig(
        mapper_ckpt=args.mapper_ckpt,
        crop_size=256,
        swap_backend='hyperswap',
        hyperswap_model=args.hyperswap_model,
        insightface_root=args.insightface_root,
        fpe_num_rounds=4,
        use_simswap_shallow_stats=not args.no_simswap_stats,
    )
    pipeline = ChaosSimSwapPipeline(config, device=device)
    engine = pipeline._get_engine()
    meta, src, sgn = load_authoritative_table(args.rule_dir)
    return device, pipeline, engine, src, sgn


def read_key(path):
    with open(path, 'r') as handle:
        text = handle.read().strip()
    return bytes.fromhex(text)


def write_key(path, key):
    os.makedirs(osp.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as handle:
        handle.write(key.hex())
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def cmd_keygen(args):
    key = new_master_key()
    path = args.key_file or osp.join(args.out, 'master.key')
    write_key(path, key)
    print('wrote master key (not printed): %s' % path)


def cmd_register(args):
    if not args.image:
        raise SystemExit('register requires --image')
    device, pipeline, engine, src, sgn = load_runtime(args)
    os.makedirs(args.out, exist_ok=True)

    orig, _, _ = engine.extract_align_crop(args.image)

    key_path = args.key_file or osp.join(args.out, 'master.key')
    if osp.isfile(key_path):
        master_key = read_key(key_path)
    else:
        master_key = new_master_key()
        write_key(key_path, master_key)

    private_pem, public_raw = generate_keypair()
    salt = secrets.token_bytes(16)
    code = control_code(master_key, salt)

    z_orig = engine.latent_from_crop_bgr(orig)
    z_np = z_orig.detach().float().cpu().numpy().reshape(1, -1)
    z_enc = apply_rules(z_np, np.array([code], np.uint16), src, sgn)

    mapper_pw = password_tensor(pm1_from_bytes(int(code).to_bytes(2, 'big')), device)
    with torch.no_grad():
        z_swap = pipeline.mapper(torch.tensor(z_enc, dtype=torch.float32, device=device), mapper_pw)
    anon = engine.swap_latent_on_crop_bgr(z_swap, orig)

    z_dec = invert_rules(z_enc, np.array([code], np.uint16), src, sgn)
    rec0 = engine.swap_latent_on_crop_bgr(
        torch.tensor(z_dec, dtype=torch.float32, device=device), anon)

    stats = engine.extract_shallow_stats(orig)
    sidecar = sidecar_to_bytes(build_sidecar(
        bgr_crop_to_tensor(orig, device, 256),
        bgr_crop_to_tensor(rec0, device, 256),
        stats,
    ))

    image_id = 'demo'
    token, meta = pack_token(image_id, master_key, z_enc.reshape(-1), sidecar, salt=salt)
    record = issue_record(private_pem, public_raw, image_id, token, master_key, {'png': anon})

    # Authorized recovery in the same process (self-check).
    z_q, _payload, _salt, _nonce = open_token(
        token, master_key, image_id, meta['token_id'], meta['binding_id'])
    z_back = invert_rules(z_q.reshape(1, -1), np.array([code], np.uint16), src, sgn)
    _rec0, rec = render_recovery(
        engine, torch.tensor(z_back, dtype=torch.float32, device=device), anon, sidecar, device, 256)

    cv2.imwrite(osp.join(args.out, 'anon.png'), anon)
    cv2.imwrite(osp.join(args.out, 'rec0.png'), rec0)
    cv2.imwrite(osp.join(args.out, 'rec.png'), rec)
    with open(osp.join(args.out, 'recovery.token'), 'w') as handle:
        handle.write(token)
    with open(osp.join(args.out, 'binding.json'), 'w') as handle:
        json.dump(record, handle, indent=2)
    with open(osp.join(args.out, 'ed25519_public.raw'), 'wb') as handle:
        handle.write(public_raw)

    print('anonymized image: %s' % osp.join(args.out, 'anon.png'))
    print('recovery token:   %s' % osp.join(args.out, 'recovery.token'))
    print('binding record:   %s' % osp.join(args.out, 'binding.json'))
    print('public key:       %s' % osp.join(args.out, 'ed25519_public.raw'))
    print('master key file:  %s' % key_path)
    print('wrote', args.out)


def cmd_recover(args):
    device, pipeline, engine, src, sgn = load_runtime(args)
    key_path = args.key_file or osp.join(args.out, 'master.key')
    master_key = read_key(key_path)

    anon = cv2.imread(osp.join(args.out, 'anon.png'))
    if anon is None:
        raise SystemExit('anon.png not found in %s' % args.out)
    token = open(osp.join(args.out, 'recovery.token')).read().strip()
    record = json.load(open(osp.join(args.out, 'binding.json')))
    with open(osp.join(args.out, 'ed25519_public.raw'), 'rb') as handle:
        public_raw = handle.read()

    header = parse_public(token)
    image_id = header['image_id']
    token_id = header['token_id']
    binding_id = header['binding_id']

    # Triple verification: token ID matching first (cheap, independent of key).
    if record.get('image_id') != image_id:
        raise SystemExit('FAIL: binding record image id mismatch')
    if record.get('token_id') != token_id.hex() or record.get('binding_id') != binding_id.hex():
        raise SystemExit('FAIL: token ID mismatch between token and binding record')

    verifier = RecoveryVerifier(public_raw)
    if not verifier.verify_record(record, anon):
        raise SystemExit('FAIL: image binding / signature / validity check')

    try:
        z_q, sidecar, salt, _nonce = open_token(token, master_key, image_id, token_id, binding_id)
    except ValueError as exc:
        raise SystemExit('FAIL: token authentication (%s)' % exc)

    code = control_code(master_key, salt)
    z_back = invert_rules(z_q.reshape(1, -1), np.array([code], np.uint16), src, sgn)
    rec0, rec = render_recovery(
        engine, torch.tensor(z_back, dtype=torch.float32, device=device), anon, sidecar, device, 256)

    cv2.imwrite(osp.join(args.out, 'recover_rec0.png'), rec0)
    cv2.imwrite(osp.join(args.out, 'recover_rec.png'), rec)
    print('recovered:', osp.join(args.out, 'recover_rec.png'))


def main():
    args = parse_args()
    if args.command == 'keygen':
        cmd_keygen(args)
    elif args.command == 'register':
        cmd_register(args)
    elif args.command == 'recover':
        cmd_recover(args)


if __name__ == '__main__':
    main()
