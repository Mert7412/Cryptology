"""AES-256-CTR and AES-256-GCM catastrophic failure under IV/nonce reuse.

Demonstrates two attacks when a 96-bit/128-bit IV repeats under the same key:
  1. AES-256-CTR keystream cancellation (C1 XOR C2 == P1 XOR P2 -> plaintext recovery).
  2. AES-256-GCM 'Forbidden Attack' (Joux, 2006): exact GF(2^128) recovery of the
     GHASH authentication key H = E_K(0^128) and live ciphertext/tag forgery verified
     against ``cryptography``'s real ``AESGCM`` implementation.
"""

from __future__ import annotations

import hashlib
import struct
import time

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from entropylab.models import AttackReport

# NIST SP 800-38D §6.3 GCM bit-reflected reduction constant: 1 + x + x^2 + x^7 + x^128.
_GCM_R = 0xE1000000000000000000000000000000


def _xor(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b, strict=True))


def gf128_mul(x: int, y: int) -> int:
    """Multiply two 128-bit integers in the GCM Galois field GF(2^128) (SP 800-38D §6.3)."""
    z = 0
    v = x
    for i in range(128):
        if (y >> (127 - i)) & 1:
            z ^= v
        lsb = v & 1
        v >>= 1
        if lsb:
            v ^= _GCM_R
    return z


def gf128_pow(base: int, exp: int) -> int:
    """Modular exponentiation in GF(2^128) (identity element in GCM bit order is 1 << 127)."""
    res = 1 << 127  # Polynomial "1" is bit 127 in SP 800-38D reflected bit order.
    cur = base
    while exp > 0:
        if exp & 1:
            res = gf128_mul(res, cur)
        cur = gf128_mul(cur, cur)
        exp >>= 1
    return res


def gf128_inv(a: int) -> int:
    """Multiplicative inverse a^{-1} = a^(2^128 - 2) in GF(2^128)."""
    if a == 0:
        raise ZeroDivisionError("Zero has no multiplicative inverse in GF(2^128)")
    return gf128_pow(a, (1 << 128) - 2)


def gf128_sqrt(a: int) -> int:
    """Exact square root in GF(2^128): since char=2, sqrt(a) = a^(2^127)."""
    cur = a
    for _ in range(127):
        cur = gf128_mul(cur, cur)
    return cur


def _aes_ecb_block(key: bytes, block: bytes) -> bytes:
    enc = Cipher(algorithms.AES(key), modes.ECB()).encryptor()
    return enc.update(block) + enc.finalize()


def run_iv_reuse_demo(seed: int | None = 4092026) -> AttackReport:
    """Execute AES-256-CTR IV-reuse plaintext recovery and AES-256-GCM Forbidden Attack."""
    t0 = time.perf_counter()

    key = hashlib.sha256(f"aes-key-{seed}".encode()).digest()
    reused_ctr_iv = hashlib.sha256(f"ctr-iv-{seed}".encode()).digest()[:16]
    reused_gcm_nonce = hashlib.sha256(f"gcm-nonce-{seed}".encode()).digest()[:12]

    # --- Part 1: AES-256-CTR Nonce/IV Reuse ---
    p1_ctr = b"WIRE_TRANSFER:FROM=0012;AMT=00050.00;NOTE=LUNCH"
    p2_ctr = b"WIRE_TRANSFER:FROM=9981;AMT=87500.00;NOTE=PAYRL"

    def ctr_encrypt(pt: bytes) -> bytes:
        enc = Cipher(algorithms.AES(key), modes.CTR(reused_ctr_iv)).encryptor()
        return enc.update(pt) + enc.finalize()

    c1_ctr = ctr_encrypt(p1_ctr)
    c2_ctr = ctr_encrypt(p2_ctr)

    # C1 XOR C2 cancels the identical AES-CTR keystream: equals P1 XOR P2.
    xor_ct = _xor(c1_ctr, c2_ctr)
    recovered_p2_ctr = _xor(xor_ct, p1_ctr)

    # --- Part 2: AES-256-GCM Forbidden Attack (Joux 2006) ---
    # Two single-block (16-byte) plaintexts encrypted under the same key & 96-bit nonce.
    p1_gcm = b"AUTH:USER=ALICE!"
    p2_gcm = b"AUTH:USER=BOBBY!"
    p_forge = b"AUTH:USER=ADMIN!"  # Attacker-chosen plaintext to forge!

    aesgcm = AESGCM(key)
    ct_tag_1 = aesgcm.encrypt(reused_gcm_nonce, p1_gcm, b"")
    ct_tag_2 = aesgcm.encrypt(reused_gcm_nonce, p2_gcm, b"")

    c1_gcm, t1_gcm = ct_tag_1[:16], ct_tag_1[16:]
    c2_gcm, t2_gcm = ct_tag_2[:16], ct_tag_2[16:]

    # For 1-block ciphertexts with empty AAD:
    #   T_i = C_i * H^2 + L * H + E_K(J_0)  in GF(2^128)
    #   T1 XOR T2 = (C1 XOR C2) * H^2  =>  H = sqrt((T1 XOR T2) * (C1 XOR C2)^{-1})
    c_diff = int.from_bytes(_xor(c1_gcm, c2_gcm), "big")
    t_diff = int.from_bytes(_xor(t1_gcm, t2_gcm), "big")
    h_sq = gf128_mul(t_diff, gf128_inv(c_diff))
    h_recovered = gf128_sqrt(h_sq)

    true_h = int.from_bytes(_aes_ecb_block(key, b"\x00" * 16), "big")

    # Recover blinding mask E_K(J_0) = T1 XOR (C1 * H^2) XOR (L * H), where L = (0 || 128).
    len_block = int.from_bytes(struct.pack(">QQ", 0, 128), "big")
    c1_int = int.from_bytes(c1_gcm, "big")
    t1_int = int.from_bytes(t1_gcm, "big")
    ek_j0 = t1_int ^ gf128_mul(c1_int, h_sq) ^ gf128_mul(len_block, h_recovered)

    # Forge ciphertext and valid authentication tag for attacker-chosen p_forge.
    c_forge_bytes = _xor(_xor(c1_gcm, p1_gcm), p_forge)
    c_forge_int = int.from_bytes(c_forge_bytes, "big")
    t_forge_int = gf128_mul(c_forge_int, h_sq) ^ gf128_mul(len_block, h_recovered) ^ ek_j0
    t_forge_bytes = t_forge_int.to_bytes(16, "big")

    # Verify forgery directly with cryptography's real AESGCM decryptor!
    decrypted_forgery = aesgcm.decrypt(reused_gcm_nonce, c_forge_bytes + t_forge_bytes, b"")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    succeeded = (
        recovered_p2_ctr == p2_ctr
        and h_recovered == true_h
        and decrypted_forgery == p_forge
    )

    return AttackReport(
        demo_id="iv_reuse_attack",
        title="AES-256-CTR & AES-256-GCM Nonce/IV Reuse Attack",
        vulnerability="Reusing an IV/nonce breaks confidentiality (CTR) and authentication (GCM GHASH key H).",
        succeeded=succeeded,
        elapsed_ms=elapsed_ms,
        summary=(
            "Recovered full secret CTR plaintext via keystream cancellation, extracted the "
            "exact 128-bit GCM GHASH key H in GF(2^128), and forged a valid AES-256-GCM tag "
            "accepted by cryptography's AESGCM decryptor."
        ),
        mitigation=(
            "Use unique 96-bit nonces generated by a monotonic counter or CSPRNG (with key "
            "rotation well before birthday bound 2^32), or adopt misuse-resistant AES-GCM-SIV (RFC 8452)."
        ),
        artifacts={
            "ctr_target_plaintext": p2_ctr.decode(),
            "ctr_recovered_plaintext": recovered_p2_ctr.decode(),
            "ctr_exact_match": recovered_p2_ctr == p2_ctr,
            "gcm_true_H_hex": f"{true_h:032x}",
            "gcm_recovered_H_hex": f"{h_recovered:032x}",
            "gcm_H_exact_match": h_recovered == true_h,
            "gcm_forged_plaintext": p_forge.decode(),
            "gcm_decrypted_forgery": decrypted_forgery.decode(),
            "gcm_forged_tag_hex": t_forge_bytes.hex(),
            "gcm_forgery_accepted": decrypted_forgery == p_forge,
        },
    )
