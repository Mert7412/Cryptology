"""ECDSA (NIST P-256) private key extraction from reused and weak-PRNG nonces.

Demonstrates why cryptographic signatures collapse completely when the per-signature
nonce k repeats or comes from a predictable PRNG, alongside RFC 6979-style mitigation.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time

from entropylab.generators.non_crypto import RANDULCGGenerator
from entropylab.models import AttackReport

# Standard NIST P-256 (secp256r1) domain parameters (FIPS 186-4 / SEC 2).
P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
P256_A = P256_P - 3
P256_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
P256_G = (
    0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
)

Point = tuple[int, int] | None  # None represents the point at infinity O.


def _point_add(p1: Point, p2: Point) -> Point:
    """Affine elliptic curve point addition over F_p for NIST P-256."""
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % P256_P == 0:
            return None
        lam = ((3 * x1 * x1 + P256_A) * pow(2 * y1, -1, P256_P)) % P256_P
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, P256_P)) % P256_P
    x3 = (lam * lam - x1 - x2) % P256_P
    y3 = (lam * (x1 - x3) - y1) % P256_P
    return (x3, y3)


def _scalar_mult(k: int, point: Point = P256_G) -> Point:
    """Double-and-add scalar multiplication k * P on NIST P-256."""
    result: Point = None
    addend = point
    k %= P256_N
    while k > 0:
        if k & 1:
            result = _point_add(result, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return result


def _hash_message(msg: bytes) -> int:
    return int.from_bytes(hashlib.sha256(msg).digest(), "big") % P256_N


def ecdsa_sign(private_key: int, msg: bytes, nonce_k: int) -> tuple[int, int]:
    """Sign ``msg`` with explicit nonce ``nonce_k`` on NIST P-256."""
    pt = _scalar_mult(nonce_k, P256_G)
    assert pt is not None
    r = pt[0] % P256_N
    z = _hash_message(msg)
    s = (pow(nonce_k, -1, P256_N) * (z + r * private_key)) % P256_N
    if r == 0 or s == 0:
        raise ValueError("Degenerate ECDSA signature (r=0 or s=0)")
    return r, s


def ecdsa_verify(public_key: Point, msg: bytes, sig: tuple[int, int]) -> bool:
    """Verify an ECDSA signature (r, s) over NIST P-256."""
    r, s = sig
    if not (1 <= r < P256_N and 1 <= s < P256_N):
        return False
    z = _hash_message(msg)
    w = pow(s, -1, P256_N)
    u1 = (z * w) % P256_N
    u2 = (r * w) % P256_N
    pt = _point_add(_scalar_mult(u1, P256_G), _scalar_mult(u2, public_key))
    return pt is not None and (pt[0] % P256_N) == r


def deterministic_nonce_hmac(private_key: int, msg: bytes) -> int:
    """Simplified RFC 6979-style HMAC-SHA256 deterministic nonce derivation."""
    key_bytes = private_key.to_bytes(32, "big")
    digest = hashlib.sha256(msg).digest()
    v = b"\x01" * 32
    k = b"\x00" * 32
    k = hmac.digest(k, v + b"\x00" + key_bytes + digest, "sha256")
    v = hmac.digest(k, v, "sha256")
    k = hmac.digest(k, v + b"\x01" + key_bytes + digest, "sha256")
    v = hmac.digest(k, v, "sha256")
    while True:
        v = hmac.digest(k, v, "sha256")
        cand = int.from_bytes(v, "big")
        if 1 <= cand < P256_N:
            return cand
        k = hmac.digest(k, v + b"\x00", "sha256")
        v = hmac.digest(k, v, "sha256")


def run_ecdsa_nonce_demo(seed: int | None = 4092026) -> AttackReport:
    """Execute both ECDSA nonce-reuse and weak-LCG nonce key recovery attacks."""
    t0 = time.perf_counter()

    # Deterministic victim keypair for reproducible reports (or random if seed=None).
    if seed is None:
        priv_d = secrets.randbelow(P256_N - 1) + 1
        reused_k = secrets.randbelow(P256_N - 1) + 1
    else:
        priv_d = int.from_bytes(hashlib.sha256(f"priv-{seed}".encode()).digest(), "big") % (P256_N - 1) + 1
        reused_k = int.from_bytes(hashlib.sha256(f"nonce-{seed}".encode()).digest(), "big") % (P256_N - 1) + 1

    pub_q = _scalar_mult(priv_d, P256_G)
    msg1 = b"SWE-409 Transaction #1: Transfer 100 EUR to Alice"
    msg2 = b"SWE-409 Transaction #2: Transfer 250 EUR to Bob"

    # --- Attack 1: Exact Nonce Reuse (k1 == k2) ---
    sig1 = ecdsa_sign(priv_d, msg1, reused_k)
    sig2 = ecdsa_sign(priv_d, msg2, reused_k)
    r1, s1 = sig1
    r2, s2 = sig2
    assert r1 == r2  # Identical r immediately flags nonce reuse to any passive observer.

    z1 = _hash_message(msg1)
    z2 = _hash_message(msg2)
    # Solve: s1 - s2 = k^{-1} (z1 - z2) mod n  =>  k = (z1 - z2) * (s1 - s2)^{-1} mod n
    recovered_k = ((z1 - z2) * pow((s1 - s2) % P256_N, -1, P256_N)) % P256_N
    # Solve: s1 * k = z1 + r * d mod n  =>  d = r^{-1} * (s1 * k - z1) mod n
    recovered_d_reuse = (pow(r1, -1, P256_N) * (s1 * recovered_k - z1)) % P256_N

    # --- Attack 2: Predictable Weak-PRNG (RANDU) Nonce ---
    victim_rng = RANDULCGGenerator(seed=1337)
    observed_token = victim_rng.next_uint32()  # Public token exposes LCG state directly.
    weak_k = int.from_bytes(victim_rng.next_bytes(32), "big") % (P256_N - 1) + 1
    msg3 = b"SWE-409 Firmware Update v2.1"
    r3, s3 = ecdsa_sign(priv_d, msg3, weak_k)

    # Attacker clones RANDU from the observed 31-bit state and predicts weak_k exactly.
    attacker_rng = RANDULCGGenerator(seed=observed_token)
    predicted_k = int.from_bytes(attacker_rng.next_bytes(32), "big") % (P256_N - 1) + 1
    z3 = _hash_message(msg3)
    recovered_d_lcg = (pow(r3, -1, P256_N) * (s3 * predicted_k - z3)) % P256_N

    # --- Mitigation Check: RFC 6979-style Deterministic Nonces ---
    det_k1 = deterministic_nonce_hmac(priv_d, msg1)
    det_k2 = deterministic_nonce_hmac(priv_d, msg2)
    det_sig1 = ecdsa_sign(priv_d, msg1, det_k1)
    det_sig2 = ecdsa_sign(priv_d, msg2, det_k2)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    succeeded = (
        ecdsa_verify(pub_q, msg1, sig1)
        and ecdsa_verify(pub_q, msg2, sig2)
        and recovered_k == reused_k
        and recovered_d_reuse == priv_d
        and recovered_d_lcg == priv_d
        and det_k1 != det_k2
        and ecdsa_verify(pub_q, msg1, det_sig1)
        and ecdsa_verify(pub_q, msg2, det_sig2)
    )

    return AttackReport(
        demo_id="ecdsa_nonce_attack",
        title="ECDSA (NIST P-256) Nonce Reuse & Weak-PRNG Key Recovery",
        vulnerability="Reused or predictable ECDSA signing nonce k leaks the 256-bit private key d.",
        succeeded=succeeded,
        elapsed_ms=elapsed_ms,
        summary=(
            "Recovered the exact 256-bit P-256 private key from (1) two signatures sharing "
            "the same nonce r and (2) a single signature whose nonce came from IBM RANDU."
        ),
        mitigation=(
            "Use RFC 6979 deterministic HMAC-DRBG nonces or a freshly seeded OS CSPRNG; "
            "never reuse a nonce or derive nonces from non-cryptographic PRNGs."
        ),
        artifacts={
            "curve": "NIST P-256 (secp256r1)",
            "true_private_key_hex": f"{priv_d:064x}",
            "recovered_key_reuse_hex": f"{recovered_d_reuse:064x}",
            "recovered_key_lcg_hex": f"{recovered_d_lcg:064x}",
            "reused_nonce_hex": f"{reused_k:064x}",
            "recovered_nonce_hex": f"{recovered_k:064x}",
            "sig1_r_hex": f"{r1:064x}",
            "sig2_r_hex": f"{r2:064x}",
            "reuse_exact_match": recovered_d_reuse == priv_d,
            "lcg_exact_match": recovered_d_lcg == priv_d,
            "rfc6979_nonces_distinct": det_k1 != det_k2,
        },
    )
