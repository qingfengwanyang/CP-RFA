"""Published identity of the frozen HSIO table.

The table is a public parameter. These hashes are the in-program copy.
A signed release file is a second check. Replacing the table file together
with RULES.json does not satisfy this module.
"""

from experiments.cprfa_k1v3.rule_table import load_table

TABLE_SHA256 = '5a3c1e09330b9539734eb9688c32d7bc7439e018d03268027921041c6ebf36d8'
PIN_SHA256 = '5a4fc8de4ee40bb2ae01513a037d7ff9698f14748d09449fb0c38be9181e77ac'
RULE_VERSION = 'k1-hsio-cuda-pin20261123-v1'
GEMM_BATCH = 256


def load_authoritative_table(directory):
    meta, src, sgn = load_table(directory)
    if meta.get('payload_sha256') != TABLE_SHA256 or meta.get('pin_sha256') != PIN_SHA256:
        raise ValueError('rule table is not the published parameter set')
    if meta.get('rule_version') != RULE_VERSION:
        raise ValueError('rule table version is not the published parameter set')
    return meta, src, sgn
