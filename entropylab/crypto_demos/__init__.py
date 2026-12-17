"""Cryptographic failure demonstrations linking weak randomness to broken security."""

from __future__ import annotations

from entropylab.crypto_demos.ecdsa_nonce_attack import run_ecdsa_nonce_demo
from entropylab.crypto_demos.iv_reuse_attack import run_iv_reuse_demo
from entropylab.crypto_demos.mt19937_state_attack import clone_mt19937, run_mt19937_state_demo, untemper_mt19937
from entropylab.models import AttackReport


def run_all_demos() -> list[AttackReport]:
    """Run all three cryptographic randomness failure demonstrations."""
    return [
        run_ecdsa_nonce_demo(),
        run_iv_reuse_demo(),
        run_mt19937_state_demo(),
    ]


__all__ = [
    "run_all_demos",
    "run_ecdsa_nonce_demo",
    "run_iv_reuse_demo",
    "run_mt19937_state_demo",
    "clone_mt19937",
    "untemper_mt19937",
]
