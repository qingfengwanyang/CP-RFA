"""V3 binding with an Ed25519 registrar.

The recovery verifier accepts only a public key. Issuing a record requires
the registrar private key and proof that the caller can open the token.
"""

import json
import time

from experiments.cprfa_k1v3 import PROTOCOL
from experiments.cprfa_k1v3.token import open_token
from experiments.cprfa_revA.binding import sha256_canvas

ALG = 'Ed25519'
BINDING_VERSION = 1


def canonical(record: dict) -> bytes:
    body = {key: value for key, value in record.items() if key != 'sig'}
    return json.dumps(body, sort_keys=True, separators=(',', ':')).encode('utf-8')


def key_id_of(public_raw: bytes) -> str:
    import hashlib
    return hashlib.sha256(public_raw).hexdigest()[:16]


def generate_keypair():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization
    private = Ed25519PrivateKey.generate()
    private_pem = private.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption())
    public_raw = private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)
    return private_pem, public_raw


def _private(pem: bytes):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import load_pem_private_key
    key = load_pem_private_key(pem, password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError('registrar key is Ed25519')
    return key


def _public(raw: bytes):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    return Ed25519PublicKey.from_public_bytes(raw)


def issue_record(private_pem, public_raw, image_id, token, secret, canvases, expires=None):
    """Sign exact canvases. Refuses if the master key does not open the token."""
    public = _public(public_raw)
    token_id = None
    binding_id = None
    # The token header carries image_id. Context ids are recovered after a
    # successful open by the caller-supplied secret; a wrong secret raises.
    from experiments.cprfa_k1v3.token import parse_public
    header = parse_public(token)
    if header['image_id'] != image_id:
        raise ValueError('image id is not this token')
    open_token(token, secret, image_id, header['token_id'], header['binding_id'])
    token_id = header['token_id']
    binding_id = header['binding_id']
    variants = []
    for label, canvas in sorted(canvases.items()):
        shape = getattr(canvas, 'shape', None)
        if shape is None or len(shape) != 3:
            continue
        variants.append({'label': label, 'sha256': sha256_canvas(canvas).hex()})
    record = {
        'alg': ALG,
        'protocol': PROTOCOL,
        'binding_version': BINDING_VERSION,
        'key_id': key_id_of(public_raw),
        'image_id': image_id,
        'token_id': token_id.hex(),
        'binding_id': binding_id.hex(),
        'expires': expires,
        'variants': variants,
    }
    record['sig'] = _private(private_pem).sign(canonical(record)).hex()
    public.verify(bytes.fromhex(record['sig']), canonical(record))
    return record


def sign_revocation(private_pem, public_raw, binding_ids):
    body = {
        'alg': ALG,
        'protocol': PROTOCOL,
        'kind': 'revocation',
        'key_id': key_id_of(public_raw),
        'binding_ids': sorted(binding_ids),
        'issued_at': int(time.time()),
    }
    body['sig'] = _private(private_pem).sign(canonical(body)).hex()
    return body


class RecoveryVerifier:
    """Holds the registrar public key only."""

    def __init__(self, public_raw: bytes, revocation=None, now=None):
        self.public_raw = bytes(public_raw)
        self.key_id = key_id_of(self.public_raw)
        self.public = _public(self.public_raw)
        self.revocation = revocation
        self.now = time.time if now is None else (lambda: now)
        if revocation is not None:
            self._check_revocation_document(revocation)

    def _check_revocation_document(self, document):
        if document.get('key_id') != self.key_id or document.get('kind') != 'revocation':
            raise ValueError('revocation document is not from this registrar')
        signature = bytes.fromhex(document['sig'])
        self.public.verify(signature, canonical(document))

    def revoked(self, binding_id_hex: str) -> bool:
        if not self.revocation:
            return False
        return binding_id_hex in self.revocation.get('binding_ids', [])

    def verify_record(self, record, canvas):
        from cryptography.exceptions import InvalidSignature
        if record.get('alg') != ALG or record.get('protocol') != PROTOCOL:
            return False
        if record.get('key_id') != self.key_id or record.get('binding_version') != BINDING_VERSION:
            return False
        try:
            self.public.verify(bytes.fromhex(record['sig']), canonical(record))
        except (InvalidSignature, ValueError):
            return False
        if record.get('expires') is not None and self.now() > record['expires']:
            return False
        if self.revoked(record['binding_id']):
            return False
        digest = sha256_canvas(canvas).hex()
        return any(item.get('sha256') == digest for item in record['variants'])
