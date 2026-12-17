"""Unit tests for all three cryptographic failure demonstrations."""

from __future__ import annotations

import unittest

from entropylab.crypto_demos import (
    run_all_demos,
    run_ecdsa_nonce_demo,
    run_iv_reuse_demo,
    run_mt19937_state_demo,
    untemper_mt19937,
)
from entropylab.crypto_demos.iv_reuse_attack import gf128_inv, gf128_mul, gf128_sqrt


class TestCryptoDemos(unittest.TestCase):
    def test_gf128_field_identities(self) -> None:
        one = 1 << 127
        a = 0x66E94BD4EF8A2C3B884CFA59CA342B2E
        self.assertEqual(gf128_mul(a, one), a)
        self.assertEqual(gf128_mul(a, gf128_inv(a)), one)
        root = gf128_sqrt(a)
        self.assertEqual(gf128_mul(root, root), a)

    def test_untemper_mt19937_exact_inverse(self) -> None:
        for state_word in (0, 1, 0xDEADBEEF, 0x12345678, 0xFFFFFFFF):
            y = state_word
            y ^= y >> 11
            y ^= (y << 7) & 0x9D2C5680
            y ^= (y << 15) & 0xEFC60000
            y ^= y >> 18
            self.assertEqual(untemper_mt19937(y & 0xFFFFFFFF), state_word)

    def test_ecdsa_nonce_attack_demo(self) -> None:
        rep = run_ecdsa_nonce_demo()
        self.assertTrue(rep.succeeded)
        self.assertTrue(rep.artifacts["reuse_exact_match"])
        self.assertTrue(rep.artifacts["lcg_exact_match"])
        self.assertTrue(rep.artifacts["rfc6979_nonces_distinct"])

    def test_iv_reuse_and_gcm_forgery_demo(self) -> None:
        rep = run_iv_reuse_demo()
        self.assertTrue(rep.succeeded)
        self.assertTrue(rep.artifacts["ctr_exact_match"])
        self.assertTrue(rep.artifacts["gcm_H_exact_match"])
        self.assertTrue(rep.artifacts["gcm_forgery_accepted"])

    def test_mt19937_state_cloning_demo(self) -> None:
        rep = run_mt19937_state_demo()
        self.assertTrue(rep.succeeded)
        self.assertTrue(rep.artifacts["key_exact_match"])
        self.assertTrue(rep.artifacts["iv_exact_match"])

    def test_run_all_demos(self) -> None:
        reports = run_all_demos()
        self.assertEqual(len(reports), 3)
        self.assertTrue(all(r.succeeded for r in reports))


if __name__ == "__main__":
    unittest.main()
