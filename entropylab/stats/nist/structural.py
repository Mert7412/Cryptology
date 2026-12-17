"""NIST SP 800-22 Rev. 1a Tests 5, 6, 9, and 10: Matrix, Spectral, Compression, and LFSR.

Implements:
  - §2.5 Binary Matrix Rank Test (GF(2) Gaussian elimination)
  - §2.6 Discrete Fourier Transform (Spectral) Test (real-packed radix-2 + Bluestein FFT)
  - §2.9 Maurer's "Universal Statistical" Test
  - §2.10 Linear Complexity Test (bit-packed GF(2) Berlekamp-Massey)
"""

from __future__ import annotations

from functools import lru_cache
import cmath
import math
import struct

from entropylab.models import TestOutcome
from entropylab.stats.bitseq import BitSequence
from entropylab.stats.special_math import chi_square_p_value, erfc

_SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# §2.5 Binary Matrix Rank Test
# ---------------------------------------------------------------------------


def _gf2_rank_probability(rows: int, cols: int, rank: int) -> float:
    """Exact theoretical probability that a random rows x cols GF(2) matrix has rank r."""
    prod = 1.0
    for i in range(rank):
        num = (1.0 - 2.0 ** (i - cols)) * (1.0 - 2.0 ** (i - rows))
        den = 1.0 - 2.0 ** (i - rank)
        prod *= num / den
    return (2.0 ** (rank * (cols + rows - rank) - rows * cols)) * prod


def _gf2_matrix_rank(mat: list[int], cols: int) -> int:
    """Compute exact rank of a binary matrix over GF(2) (one int bitmask per row)."""
    rows = len(mat)
    rank = 0
    for col in range(cols - 1, -1, -1):
        bit = 1 << col
        pivot = -1
        for r in range(rank, rows):
            if mat[r] & bit:
                pivot = r
                break
        if pivot == -1:
            continue
        if pivot != rank:
            mat[rank], mat[pivot] = mat[pivot], mat[rank]
        prow = mat[rank]
        for r in range(rank + 1, rows):
            if mat[r] & bit:
                mat[r] ^= prow
        rank += 1
        if rank == rows:
            break
    return rank


def binary_matrix_rank(
    seq: BitSequence,
    rows: int = 32,
    cols: int = 32,
    alpha: float = 0.01,
) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.5 Binary Matrix Rank Test."""
    block_bits = rows * cols
    num_matrices = seq.n_bits // block_bits
    if num_matrices < 1:
        return TestOutcome("matrix_rank", "Binary Matrix Rank", "2.5", 0.0, False, alpha, applicable=False)

    full_rank = min(rows, cols)
    f_full = 0
    f_m1 = 0

    if rows == 32 and cols == 32:
        # Fast path: each 32x32 matrix is 128 bytes = 32 big-endian uint32 rows.
        data = seq.data
        unpack = struct.Struct(">32I").unpack_from
        for idx in range(num_matrices):
            rank = _gf2_matrix_rank(list(unpack(data, idx * 128)), 32)
            if rank == 32:
                f_full += 1
            elif rank == 31:
                f_m1 += 1
    else:
        bits = seq.to_list()
        for idx in range(num_matrices):
            base = idx * block_bits
            mat: list[int] = []
            for r in range(rows):
                val = 0
                row_start = base + r * cols
                for c in range(cols):
                    val = (val << 1) | bits[row_start + c]
                mat.append(val)
            rank = _gf2_matrix_rank(mat, cols)
            if rank == full_rank:
                f_full += 1
            elif rank == full_rank - 1:
                f_m1 += 1

    f_rem = num_matrices - f_full - f_m1
    p_full = _gf2_rank_probability(rows, cols, full_rank)
    p_m1 = _gf2_rank_probability(rows, cols, full_rank - 1)
    p_rem = max(1e-15, 1.0 - p_full - p_m1)

    chi2 = (
        (f_full - p_full * num_matrices) ** 2 / (p_full * num_matrices)
        + (f_m1 - p_m1 * num_matrices) ** 2 / (p_m1 * num_matrices)
        + (f_rem - p_rem * num_matrices) ** 2 / (p_rem * num_matrices)
    )
    # SP 800-22 §2.5.4: df = 2 -> igamc(1, chi2 / 2) == exp(-chi2 / 2).
    p_val = math.exp(-0.5 * chi2)
    return TestOutcome(
        test_id="matrix_rank",
        name="Binary Matrix Rank",
        nist_section="2.5",
        p_value=p_val,
        passed=p_val >= alpha,
        alpha=alpha,
        details={"N": num_matrices, "f_full": f_full, "f_m1": f_m1, "f_rem": f_rem, "chi2": chi2},
    )


# ---------------------------------------------------------------------------
# §2.6 Discrete Fourier Transform (Spectral) Test
# ---------------------------------------------------------------------------


def _build_byte_complex_pairs_lut() -> tuple[tuple[complex, complex, complex, complex], ...]:
    """Map each byte to 4 complex pairs packing even bits (real) and odd bits (imag)."""
    lut: list[tuple[complex, complex, complex, complex]] = []
    for byte_val in range(256):
        b = [1.0 if ((byte_val >> s) & 1) else -1.0 for s in range(7, -1, -1)]
        lut.append(
            (
                complex(b[0], b[1]),
                complex(b[2], b[3]),
                complex(b[4], b[5]),
                complex(b[6], b[7]),
            )
        )
    return tuple(lut)


_BYTE_COMPLEX_PAIRS = _build_byte_complex_pairs_lut()


@lru_cache(maxsize=8)
def _fft_plan(n: int, inverse: bool) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[complex, ...], ...]]:
    """Precompute bit-reversal swap pairs and per-stage twiddle factors for size n."""
    swaps: list[tuple[int, int]] = []
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            swaps.append((i, j))

    sign = 2.0 * math.pi if inverse else -2.0 * math.pi
    stages: list[tuple[complex, ...]] = []
    length = 2
    while length <= n:
        half = length >> 1
        step = sign / length
        stages.append(tuple(complex(math.cos(step * k), math.sin(step * k)) for k in range(half)))
        length <<= 1
    return tuple(swaps), tuple(stages)


def _fft_radix2(buf: list[complex], *, inverse: bool = False) -> None:
    """In-place iterative Cooley-Tukey radix-2 FFT (requires len(buf) to be power of 2)."""
    n = len(buf)
    if n <= 1:
        return

    swaps, stages = _fft_plan(n, inverse)
    for i, j in swaps:
        buf[i], buf[j] = buf[j], buf[i]

    # Stage 1 (length=2): twiddle is always 1+0j (no complex multiply needed).
    for i in range(0, n, 2):
        u = buf[i]
        v = buf[i + 1]
        buf[i] = u + v
        buf[i + 1] = u - v

    # Remaining stages (length=4..n) with cached twiddles.
    length = 4
    for twiddles in stages[1:]:
        half = length >> 1
        for start in range(0, n, length):
            top = start + half
            for k, w in enumerate(twiddles):
                i0 = start + k
                i1 = top + k
                u = buf[i0]
                v = buf[i1] * w
                buf[i0] = u + v
                buf[i1] = u - v
        length <<= 1

    if inverse:
        inv_n = 1.0 / n
        for i in range(n):
            buf[i] *= inv_n


def _real_fft_half_mags_pow2(data: bytes, n: int) -> list[float]:
    """Exact first-half DFT magnitudes |X[0..n/2-1]| using an n/2 complex FFT."""
    half = n >> 1
    lut = _BYTE_COMPLEX_PAIRS
    z: list[complex] = []
    extend = z.extend
    for b in data[: n >> 3]:
        extend(lut[b])

    _fft_radix2(z)

    # Unpack real-input DFT from half-size complex DFT Z:
    #   E_k = 0.5 * (Z_k + conj(Z_{half-k}))
    #   O_k = -0.5j * (Z_k - conj(Z_{half-k}))
    #   X_k = E_k + exp(-2*pi*j*k / n) * O_k
    mags = [0.0] * half
    z0 = z[0]
    mags[0] = abs(z0.real + z0.imag)
    angle_step = -2.0 * math.pi / n
    cos = math.cos
    sin = math.sin
    for k in range(1, half):
        zk = z[k]
        zmk = z[half - k].conjugate()
        ek = 0.5 * (zk + zmk)
        ok = complex(0.0, -0.5) * (zk - zmk)
        ang = angle_step * k
        wk = complex(cos(ang), sin(ang))
        mags[k] = abs(ek + wk * ok)
    return mags


def _bluestein_fft_half_mags(values: list[float]) -> list[float]:
    """Exact O(n log n) Bluestein chirp-z DFT magnitudes for arbitrary sequence length n."""
    n = len(values)
    m = 1 << (2 * n - 1).bit_length()

    chirp = [cmath.exp(complex(0.0, -math.pi * ((k * k) % (2 * n)) / n)) for k in range(n)]
    a = [0j] * m
    b = [0j] * m
    for k in range(n):
        a[k] = values[k] * chirp[k]
    b[0] = 1.0 + 0j
    for k in range(1, n):
        conj_c = chirp[k].conjugate()
        b[k] = conj_c
        b[m - k] = conj_c

    _fft_radix2(a)
    _fft_radix2(b)
    for k in range(m):
        a[k] *= b[k]
    _fft_radix2(a, inverse=True)

    half = n // 2
    return [abs(a[k] * chirp[k]) for k in range(half)]


def spectral_dft(seq: BitSequence, alpha: float = 0.01) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.6 Discrete Fourier Transform (Spectral) Test."""
    n = seq.n_bits
    if n < 8:
        return TestOutcome("spectral", "Discrete Fourier Transform", "2.6", 0.0, False, alpha, applicable=False)

    # Fast half-size real-packed FFT when n is a power of 2 >= 16; Bluestein otherwise.
    if (n & (n - 1)) == 0 and n >= 16:
        mags = _real_fft_half_mags_pow2(seq.data, n)
    else:
        values = [1.0 if b else -1.0 for b in seq.to_list()]
        mags = _bluestein_fft_half_mags(values)

    threshold = math.sqrt(math.log(1.0 / 0.05) * n)
    n0 = 0.95 * n / 2.0
    n1 = sum(1 for mag in mags if mag < threshold)

    # SP 800-22 Rev. 1a §2.6.4 uses denominator sqrt(n * 0.95 * 0.05 / 4).
    d = (n1 - n0) / math.sqrt(n * 0.95 * 0.05 / 4.0)
    p_val = erfc(abs(d) / _SQRT2)
    return TestOutcome(
        test_id="spectral",
        name="Discrete Fourier Transform",
        nist_section="2.6",
        p_value=p_val,
        passed=p_val >= alpha,
        alpha=alpha,
        details={"n": n, "threshold": threshold, "n0": n0, "n1": n1, "d": d},
    )


# ---------------------------------------------------------------------------
# §2.9 Maurer's "Universal Statistical" Test
# ---------------------------------------------------------------------------

# Expected values and variances for L = 2..16 (L=6..16 from NIST SP 800-22 §2.9.4;
# L=2..5 from Maurer 1992 / SP 800-22 §2.9.8 for short worked-example validation).
_MAURER_TABLE: dict[int, tuple[float, float]] = {
    2: (1.5374383, 1.338),
    3: (2.4016068, 1.901),
    4: (3.3112247, 2.358),
    5: (4.2534266, 2.705),
    6: (5.2177052, 2.954),
    7: (6.1962507, 3.125),
    8: (7.1836656, 3.238),
    9: (8.1764248, 3.311),
    10: (9.1723243, 3.356),
    11: (10.170032, 3.384),
    12: (11.168765, 3.401),
    13: (12.168070, 3.410),
    14: (13.167693, 3.416),
    15: (14.167488, 3.419),
    16: (15.167379, 3.421),
}

# NIST SP 800-22 §2.9.4 automatic (min_n, L, Q) thresholds.
_MAURER_THRESHOLDS: tuple[tuple[int, int, int], ...] = (
    (10_590_617_600, 16, 655_360),
    (4_964_352_000, 15, 327_680),
    (2_316_697_600, 14, 163_840),
    (1_075_609_600, 13, 81_920),
    (496_435_200, 12, 40_960),
    (227_532_800, 11, 20_480),
    (103_424_000, 10, 10_240),
    (46_540_800, 9, 5_120),
    (20_684_800, 8, 2_560),
    (904_960, 7, 1_280),
    (387_840, 6, 640),
)


def _extract_l_bit_blocks(data: bytes, n_bits: int, block_len: int) -> list[int]:
    """Unpack MSB-first ``block_len``-bit symbols efficiently using byte-group slicing."""
    total_blocks = n_bits // block_len
    if block_len == 7:
        # 7 bytes == 56 bits == exactly 8 symbols of 7 bits.
        blocks: list[int] = []
        append = blocks.append
        full_groups = total_blocks // 8
        from_bytes = int.from_bytes
        for g in range(full_groups):
            w = from_bytes(data[g * 7 : g * 7 + 7], "big")
            append((w >> 49) & 0x7F)
            append((w >> 42) & 0x7F)
            append((w >> 35) & 0x7F)
            append((w >> 28) & 0x7F)
            append((w >> 21) & 0x7F)
            append((w >> 14) & 0x7F)
            append((w >> 7) & 0x7F)
            append(w & 0x7F)
        rem_start = full_groups * 8
        if rem_start < total_blocks:
            tail_bit = rem_start * 7
            tail_bytes = data[tail_bit >> 3 :]
            tail_int = from_bytes(tail_bytes, "big")
            tail_total_bits = len(tail_bytes) * 8
            offset_in_tail = tail_bit & 7
            for idx in range(rem_start, total_blocks):
                shift = tail_total_bits - offset_in_tail - (idx - rem_start + 1) * 7
                append((tail_int >> shift) & 0x7F)
        return blocks

    # General L-bit extraction using sliding bit accumulator.
    blocks = []
    append = blocks.append
    mask = (1 << block_len) - 1
    acc = 0
    acc_bits = 0
    for byte_val in data:
        acc = (acc << 8) | byte_val
        acc_bits += 8
        while acc_bits >= block_len and len(blocks) < total_blocks:
            acc_bits -= block_len
            append((acc >> acc_bits) & mask)
            acc &= (1 << acc_bits) - 1
        if len(blocks) == total_blocks:
            break
    return blocks


def maurer_universal(
    seq: BitSequence,
    block_len: int | None = None,
    init_blocks: int | None = None,
    alpha: float = 0.01,
) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.9 Maurer's 'Universal Statistical' Test."""
    n = seq.n_bits
    if block_len is None or init_blocks is None:
        chosen = next((row for row in _MAURER_THRESHOLDS if n >= row[0]), None)
        if chosen is None:
            return TestOutcome("maurer_universal", "Maurer's Universal", "2.9", 0.0, False, alpha, applicable=False)
        _, block_len, init_blocks = chosen

    if block_len not in _MAURER_TABLE:
        raise ValueError(f"Unsupported Maurer block length L={block_len}")

    total_blocks = n // block_len
    k_blocks = total_blocks - init_blocks
    if k_blocks <= 0:
        return TestOutcome("maurer_universal", "Maurer's Universal", "2.9", 0.0, False, alpha, applicable=False)

    symbols = _extract_l_bit_blocks(seq.data, n, block_len)
    last_pos = [0] * (1 << block_len)

    # Initialization segment (1-indexed positions per SP 800-22 §2.9.4).
    for i in range(init_blocks):
        last_pos[symbols[i]] = i + 1

    # Test segment
    log2 = math.log2
    total_log = 0.0
    for idx in range(init_blocks, total_blocks):
        sym = symbols[idx]
        pos = idx + 1
        total_log += log2(pos - last_pos[sym])
        last_pos[sym] = pos

    f_n = total_log / k_blocks
    expected, variance = _MAURER_TABLE[block_len]
    # Coron's exact finite-sample variance factor (SP 800-22 §2.9.4 step 5).
    c_factor = 0.7 - (0.8 / block_len) + (4.0 + 32.0 / block_len) * (k_blocks ** (-3.0 / block_len)) / 15.0
    sigma = c_factor * math.sqrt(variance / k_blocks)
    p_val = erfc(abs(f_n - expected) / (_SQRT2 * sigma))

    return TestOutcome(
        test_id="maurer_universal",
        name="Maurer's Universal",
        nist_section="2.9",
        p_value=p_val,
        passed=p_val >= alpha,
        alpha=alpha,
        details={"L": block_len, "Q": init_blocks, "K": k_blocks, "f_n": f_n, "sigma": sigma},
    )


# ---------------------------------------------------------------------------
# §2.10 Linear Complexity Test (Bit-Packed GF(2) Berlekamp-Massey)
# ---------------------------------------------------------------------------

_LC_PROBS = (0.010417, 0.03125, 0.125, 0.5, 0.25, 0.0625, 0.020833)


def berlekamp_massey_gf2(block_int: int, block_len: int) -> int:
    """Compute GF(2) linear complexity of an MSB-first ``block_len``-bit integer.

    Uses Python arbitrary-precision integers to represent the connection polynomial C,
    previous polynomial B, and reversed bit history in O(M) C-level bit operations.
    """
    c_poly = 1
    b_poly = 1
    lin_comp = 0
    last_shift = -1
    hist = 0
    mask = (1 << (block_len + 1)) - 1

    for i in range(block_len):
        bit = (block_int >> (block_len - 1 - i)) & 1
        hist = ((hist << 1) | bit) & mask
        # Bit j of c_poly aligns with s[i - j] in hist.
        if (c_poly & hist).bit_count() & 1:
            temp = c_poly
            c_poly ^= b_poly << (i - last_shift)
            if 2 * lin_comp <= i:
                lin_comp = i + 1 - lin_comp
                last_shift = i
                b_poly = temp
    return lin_comp


def linear_complexity(seq: BitSequence, block_size: int = 500, alpha: float = 0.01) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.10 Linear Complexity Test."""
    n = seq.n_bits
    num_blocks = n // block_size
    if block_size < 2 or num_blocks < 1:
        return TestOutcome("linear_complexity", "Linear Complexity", "2.10", 0.0, False, alpha, applicable=False)

    mu = (
        block_size / 2.0
        + (9.0 + (-1.0) ** (block_size + 1)) / 36.0
        - (block_size / 3.0 + 2.0 / 9.0) / (2.0**block_size)
    )
    sign = -1.0 if (block_size & 1) else 1.0
    counts = [0] * 7

    # Extract each M-bit block directly from its byte slice to avoid shifting a 1M-bit int.
    data = seq.data
    mask = (1 << block_size) - 1
    bm = berlekamp_massey_gf2
    from_bytes = int.from_bytes

    for idx in range(num_blocks):
        bit_start = idx * block_size
        bit_end = bit_start + block_size
        byte_start = bit_start >> 3
        byte_end = (bit_end + 7) >> 3
        right_pad = (byte_end << 3) - bit_end
        block_int = (from_bytes(data[byte_start:byte_end], "big") >> right_pad) & mask
        l_i = bm(block_int, block_size)
        t_i = sign * (l_i - mu) + (2.0 / 9.0)

        if t_i <= -2.5:
            counts[0] += 1
        elif t_i <= -1.5:
            counts[1] += 1
        elif t_i <= -0.5:
            counts[2] += 1
        elif t_i <= 0.5:
            counts[3] += 1
        elif t_i <= 1.5:
            counts[4] += 1
        elif t_i <= 2.5:
            counts[5] += 1
        else:
            counts[6] += 1

    chi2 = sum((counts[i] - num_blocks * _LC_PROBS[i]) ** 2 / (num_blocks * _LC_PROBS[i]) for i in range(7))
    p_val = chi_square_p_value(chi2, 6)
    return TestOutcome(
        test_id="linear_complexity",
        name="Linear Complexity",
        nist_section="2.10",
        p_value=p_val,
        passed=p_val >= alpha,
        alpha=alpha,
        details={"M": block_size, "N": num_blocks, "counts": counts, "chi2": chi2},
    )
