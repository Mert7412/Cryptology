"""Unit tests verifying all 12 random number generators and standard test vectors."""

from __future__ import annotations

import unittest

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from entropylab.generators import (
    CTRDRBGAES256Generator,
    ChaCha20CSPRNGGenerator,
    HMACDRBGSHA256Generator,
    HashDRBGSHA256Generator,
    MersenneTwisterGenerator,
    RANDULCGGenerator,
    REGISTRY,
    chacha20_block,
)


class TestGenerators(unittest.TestCase):
    def test_registry_has_12_generators(self) -> None:
        self.assertEqual(len(REGISTRY.list_specs()), 12)
        for spec in REGISTRY.list_specs():
            gen = REGISTRY.create(spec.id, seed=12345 if spec.seedable else None)
            out = gen.next_bytes(64)
            self.assertEqual(len(out), 64, msg=f"Generator {spec.id} wrong byte length")

    def test_rfc8439_chacha20_official_vector(self) -> None:
        # RFC 8439 §2.3.2 official ChaCha20 block function test vector.
        key = bytes(range(32))
        nonce = bytes.fromhex("000000090000004a00000000")
        expected = bytes.fromhex(
            "10f1e7e4d13b5915500fdd1fa32071c4"
            "c7d1f4c733c068030422aa9ac3d46c4e"
            "d2826446079faa0914c2d705d98b02a2"
            "b5129cd1de164eb9cbd083e8a2503c4e"
        )
        self.assertEqual(chacha20_block(key, 1, nonce), expected)

    def test_mt19937_official_seed_5489(self) -> None:
        # Standard reference outputs for MT19937(seed=5489).
        gen = MersenneTwisterGenerator(seed=5489)
        expected = [3499211612, 581869302, 3890346734, 3586334585, 545404204]
        actual = [gen.next_uint32() for _ in range(5)]
        self.assertEqual(actual, expected)

    def test_randu_hyperplane_identity(self) -> None:
        # Classic IBM RANDU defect: X_{k+2} - 6*X_{k+1} + 9*X_k == 0 (mod 2^31).
        gen = RANDULCGGenerator(seed=1)
        seq = [gen.next_uint32() for _ in range(50)]
        self.assertEqual(seq[0], 65539)
        for k in range(len(seq) - 2):
            self.assertEqual((seq[k + 2] - 6 * seq[k + 1] + 9 * seq[k]) % (1 << 31), 0)

    def test_drbg_determinism_and_reseeding(self) -> None:
        for cls in (HashDRBGSHA256Generator, HMACDRBGSHA256Generator, CTRDRBGAES256Generator, ChaCha20CSPRNGGenerator):
            g1 = cls(seed=b"fixed-seed-material-for-kat-verification")
            g2 = cls(seed=b"fixed-seed-material-for-kat-verification")
            self.assertEqual(g1.next_bytes(256), g2.next_bytes(256))

            # Distinct seed yields distinct output.
            g3 = cls(seed=b"different-seed-material-for-kat-check!!")
            self.assertNotEqual(g1.next_bytes(64), g3.next_bytes(64))

            # Reseed diverges state.
            g1.reseed(b"fresh-reseed-entropy-block-1234567890")
            self.assertNotEqual(g1.next_bytes(64), g2.next_bytes(64))

    def test_ctr_drbg_ctr_matches_explicit_ecb(self) -> None:
        # Confirm CTR-mode fast path matches SP 800-90A block-by-block AES-ECB increment.
        g = CTRDRBGAES256Generator(seed=b"ctr-drbg-parity-check")
        key_before = g._key  # noqa: SLF001
        v_before = int.from_bytes(g._v, "big")  # noqa: SLF001
        out = g.next_bytes(48)

        enc = Cipher(algorithms.AES(key_before), modes.ECB()).encryptor()
        manual = bytearray()
        for i in range(1, 4):
            ctr = ((v_before + i) & ((1 << 128) - 1)).to_bytes(16, "big")
            manual.extend(enc.update(ctr))
        self.assertEqual(out, bytes(manual))

    def test_biased_control_empirical_mean(self) -> None:
        gen = REGISTRY.create("synth_biased")
        buf = gen.next_bytes(16_384)
        ones = int.from_bytes(buf, "big").bit_count()
        ratio = ones / (len(buf) * 8)
        self.assertGreater(ratio, 0.504)
        self.assertLess(ratio, 0.516)


if __name__ == "__main__":
    unittest.main()
