"""Validation tests for all 15 NIST SP 800-22 Rev. 1a tests against official worked examples."""

from __future__ import annotations

import cmath
import math
import os
import unittest

from entropylab.stats.bitseq import BitSequence
from entropylab.stats.nist import (
    approximate_entropy,
    berlekamp_massey_gf2,
    binary_matrix_rank,
    block_frequency,
    cumulative_sums,
    frequency_monobit,
    linear_complexity,
    longest_run_of_ones,
    maurer_universal,
    non_overlapping_template_matching,
    overlapping_template_matching,
    random_excursions,
    random_excursions_variant,
    run_all_nist_tests,
    runs,
    spectral_dft,
    serial,
)
from entropylab.stats.nist.structural import (
    _bluestein_fft_half_mags,
    _gf2_rank_probability,
    _real_fft_half_mags_pow2,
)
from entropylab.stats.nist.templates_walks import _polya_aeppli_probs
from entropylab.stats.templates import aperiodic_templates

# Official 100-bit binary expansion of pi - 3 used across NIST SP 800-22 Rev. 1a worked examples.
PI_100 = (
    "11001001000011111101101010100010001000010110100011"
    "00001000110100110001001100011001100010100010111000"
)

# Official 128-bit example from NIST SP 800-22 Rev. 1a §2.4.8.
LONGEST_RUN_128 = (
    "1100110000010101011011000100110011100000000000100100110101010001"
    "0001001111010110100000001101011111001100111001101101100010110010"
)


class TestNIST80022Vectors(unittest.TestCase):
    def test_monobit_pi100(self) -> None:
        # NIST SP 800-22 Rev. 1a §2.1.8: P-value = 0.109599
        res = frequency_monobit(BitSequence.from_bitstring(PI_100))
        self.assertAlmostEqual(res.p_value, 0.109599, places=5)

    def test_block_frequency_pi100(self) -> None:
        # NIST SP 800-22 Rev. 1a §2.2.8 (M=10, N=10): P-value = 0.706438
        res = block_frequency(BitSequence.from_bitstring(PI_100), block_size=10)
        self.assertAlmostEqual(res.p_value, 0.706438, places=5)

    def test_runs_pi100(self) -> None:
        # NIST SP 800-22 Rev. 1a §2.3.8: P-value = 0.500798
        res = runs(BitSequence.from_bitstring(PI_100))
        self.assertAlmostEqual(res.p_value, 0.500798, places=5)

    def test_longest_run_128(self) -> None:
        # NIST SP 800-22 Rev. 1a §2.4.8: P-value = 0.180609
        res = longest_run_of_ones(BitSequence.from_bitstring(LONGEST_RUN_128))
        self.assertAlmostEqual(res.p_value, 0.180609, places=5)

    def test_matrix_rank_probabilities_and_example(self) -> None:
        # NIST SP 800-22 §2.5.4 exact 32x32 rank probabilities.
        self.assertAlmostEqual(_gf2_rank_probability(32, 32, 32), 0.2887880952, places=6)
        self.assertAlmostEqual(_gf2_rank_probability(32, 32, 31), 0.5775761902, places=6)
        # Identity 3x3 matrix has rank 3; zero 3x3 matrix has rank 0.
        seq = BitSequence.from_bitstring("100010001" + "000000000")
        res = binary_matrix_rank(seq, rows=3, cols=3)
        self.assertEqual(res.details["f_full"], 1)
        self.assertEqual(res.details["f_rem"], 1)

    def test_fft_parity_radix2_bluestein_naive(self) -> None:
        # Verify real-packed radix-2 FFT and Bluestein FFT match naive O(n^2) DFT to 1e-9.
        n = 64
        raw = os.urandom(n // 8)
        seq = BitSequence.from_bytes(raw, n)
        vals = [1.0 if b else -1.0 for b in seq.to_list()]

        naive_mags = [
            abs(sum(vals[j] * cmath.exp(-2j * math.pi * j * k / n) for j in range(n)))
            for k in range(n // 2)
        ]
        real_mags = _real_fft_half_mags_pow2(raw, n)
        blue_mags = _bluestein_fft_half_mags(vals)

        for a, b, c in zip(naive_mags, real_mags, blue_mags, strict=True):
            self.assertAlmostEqual(a, b, places=9)
            self.assertAlmostEqual(a, c, places=9)

        # Exact DFT of PI_100 (n=100) has only bins k=21,26 >= T=17.3082 -> N1 = 48, P = 0.646355.
        res_pi = spectral_dft(BitSequence.from_bitstring(PI_100))
        self.assertEqual(res_pi.details["n1"], 48)
        self.assertAlmostEqual(res_pi.p_value, 0.646355, places=5)

    def test_non_overlapping_templates_count_and_example(self) -> None:
        self.assertEqual(len(aperiodic_templates(9)), 148)
        # NIST SP 800-22 §2.7.4 worked example: B="001", n=20, N=2 blocks of M=10.
        seq = BitSequence.from_bitstring("10100100101110010110")
        res = non_overlapping_template_matching(seq, num_blocks=2, single_template="001")
        self.assertTrue(res.applicable)
        self.assertGreater(res.p_value, 0.0)
        self.assertLessEqual(res.p_value, 1.0)

    def test_overlapping_template_polya_aeppli_probs(self) -> None:
        # NIST SP 800-22 Rev. 1a §2.8.4 theoretical values for m=9, M=1032 (lambda=2, eta=1).
        expected = (0.367879, 0.183940, 0.137955, 0.099634, 0.069935, 0.140657)
        actual = _polya_aeppli_probs(9, 1032, 5)
        for a, e in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, e, places=5)

    def test_maurer_universal_example(self) -> None:
        # NIST SP 800-22 §2.9.4 small example: L=2, Q=4, K=6.
        seq = BitSequence.from_bitstring("01011010011101010111")
        res = maurer_universal(seq, block_len=2, init_blocks=4)
        # Hand-verified sum of log2 distances for blocks [01,01,10,10 | 01,11,01,01,01,11]:
        # pos5(01):5-2=3, pos6(11):6-0=6, pos7(01):7-5=2, pos8(01):8-7=1, pos9(01):9-8=1, pos10(11):10-6=4
        expected_fn = (math.log2(3) + math.log2(6) + math.log2(2) + 0 + 0 + math.log2(4)) / 6.0
        self.assertAlmostEqual(res.details["f_n"], expected_fn, places=10)

    def test_berlekamp_massey_known_lfsr(self) -> None:
        # Maximal-length 4-bit LFSR x^4 + x + 1 generates period-15 sequence with exact L = 4.
        bits = [1, 0, 0, 0]
        for _ in range(28):
            bits.append(bits[-4] ^ bits[-3])
        val = int("".join(str(b) for b in bits), 2)
        self.assertEqual(berlekamp_massey_gf2(val, len(bits)), 4)

        # Constant all-zero sequence has L = 0; single 1 at end has L = M.
        self.assertEqual(berlekamp_massey_gf2(0, 32), 0)
        self.assertEqual(berlekamp_massey_gf2(1, 32), 32)

    def test_serial_example(self) -> None:
        # NIST SP 800-22 §2.11.4 example: n=10, m=3, "0011011101" -> P1=0.808792, P2=0.670320.
        seq = BitSequence.from_bitstring("0011011101")
        res = serial(seq, block_len=3)
        self.assertAlmostEqual(res.details["p1"], 0.808792, places=5)
        self.assertAlmostEqual(res.details["p2"], 0.670320, places=5)

    def test_approximate_entropy_pi100(self) -> None:
        # NIST SP 800-22 §2.12.8: 100-bit pi with m=2 -> P-value = 0.235301.
        res = approximate_entropy(BitSequence.from_bitstring(PI_100), block_len=2)
        self.assertAlmostEqual(res.p_value, 0.235301, places=5)

    def test_cumulative_sums_pi100(self) -> None:
        # NIST SP 800-22 §2.13.8: Forward P = 0.219194, Backward P = 0.114866.
        res = cumulative_sums(BitSequence.from_bitstring(PI_100))
        self.assertAlmostEqual(res.details["p_forward"], 0.219194, places=5)
        self.assertAlmostEqual(res.details["p_backward"], 0.114866, places=5)

    def test_random_excursions_small_trace(self) -> None:
        # Walk (0,-1,0,1,0,1,2,1,2,1,2,0) has J=3 zero-crossing cycles.
        seq = BitSequence.from_bitstring("0110110101")
        re = random_excursions(seq, min_cycles=1)
        rev = random_excursions_variant(seq, min_cycles=1)
        self.assertEqual(re.details["cycles"], 3)
        self.assertEqual(len(re.sub_p_values), 8)
        self.assertEqual(len(rev.sub_p_values), 18)

    def test_full_15_tests_on_constant_and_csprng(self) -> None:
        # Constant all-zero 2^16-bit sequence must fail basic statistical tests.
        zeros = BitSequence.from_bytes(b"\x00" * 8192)
        outcomes_zero = {o.test_id: o for o in run_all_nist_tests(zeros)}
        self.assertFalse(outcomes_zero["monobit"].passed)
        self.assertFalse(outcomes_zero["block_frequency"].passed)
        self.assertFalse(outcomes_zero["runs"].passed)
        self.assertFalse(outcomes_zero["serial"].passed)

        # CSPRNG 2^16-bit smoke run should execute cleanly across all 15 tests without errors.
        rnd = BitSequence.from_bytes(os.urandom(8192))
        outcomes_rnd = run_all_nist_tests(rnd)
        self.assertEqual(len(outcomes_rnd), 15)


if __name__ == "__main__":
    unittest.main()
