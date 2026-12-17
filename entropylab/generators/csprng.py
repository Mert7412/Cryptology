"""Cryptographically Secure PRNG (CSPRNG) implementations.

Includes:
  - OS hardware-seeded CSPRNG (``os.urandom`` / Linux ChaCha20 CRNG)
  - NIST SP 800-90A Rev. 1 ``Hash_DRBG`` (SHA-256)
  - NIST SP 800-90A Rev. 1 ``HMAC_DRBG`` (SHA-256)
  - NIST SP 800-90A Rev. 1 ``CTR_DRBG`` (AES-256 with derivation function)
  - RFC 8439 ``ChaCha20`` stream CSPRNG with forward-secrecy rekeying
"""

from __future__ import annotations

import hashlib
import hmac
import os
import struct

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from entropylab.generators.base import RandomGenerator, validate_byte_count
from entropylab.models import GeneratorSpec

_MASK_32 = 0xFFFFFFFF
_MASK_128 = (1 << 128) - 1
_MASK_440 = (1 << 440) - 1


def _normalize_seed(seed: bytes | int | None, size: int) -> bytes:
    """Convert an optional user seed into fixed-length seed material."""
    if seed is None:
        return os.urandom(size)
    if isinstance(seed, int):
        raw = seed.to_bytes(max(1, (seed.bit_length() + 7) // 8), "big", signed=False)
        return hashlib.sha512(raw).digest()[:size]
    if len(seed) >= size:
        return seed[:size]
    return hashlib.sha512(seed).digest()[:size]


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b, strict=True))


class OSCSPRNGGenerator(RandomGenerator):
    """Operating-system CSPRNG backed by ``os.urandom`` (Linux ChaCha20 CRNG)."""

    spec = GeneratorSpec(
        id="csprng_os",
        name="OS CSPRNG (os.urandom)",
        category="CSPRNG",
        entropy_source="OS kernel CRNG seeded by CPU RDSEED & hardware interrupts",
        cryptographic=True,
        seedable=False,
        description=(
            "Linux getrandom()/urandom kernel ChaCha20 CSPRNG continuously reseeded "
            "from hardware entropy sources (RDSEED/RDRAND and interrupt jitter)."
        ),
    )

    def next_bytes(self, num_bytes: int) -> bytes:
        validate_byte_count(num_bytes)
        return os.urandom(num_bytes)


class HashDRBGSHA256Generator(RandomGenerator):
    """NIST SP 800-90A Rev. 1 §10.1.1 Hash_DRBG instantiated with SHA-256."""

    SEEDLEN_BITS = 440
    SEEDLEN_BYTES = 55  # 440 / 8
    MAX_BYTES_PER_REQUEST = 65536

    spec = GeneratorSpec(
        id="csprng_hash_drbg",
        name="NIST Hash_DRBG (SHA-256)",
        category="CSPRNG",
        entropy_source="SHA-256 Hash_DRBG (SP 800-90A §10.1.1)",
        cryptographic=True,
        seedable=True,
        description=(
            "Original NIST SP 800-90A Rev. 1 Hash_DRBG (SHA-256, 440-bit state V/C) "
            "with Hash_df derivation, explicit reseeding, and state update per request."
        ),
    )

    def __init__(
        self,
        seed: bytes | int | None = None,
        nonce: bytes = b"EntropyLab-HashDRBG",
        personalization: bytes = b"",
    ) -> None:
        self._v: bytes = b""
        self._c: bytes = b""
        self._reseed_counter: int = 0
        self.reseed(seed, nonce=nonce, personalization=personalization)

    @staticmethod
    def _hash_df(input_string: bytes, num_bits: int) -> bytes:
        """NIST SP 800-90A §10.3.1 Hash_df derivation function (SHA-256)."""
        num_bytes = (num_bits + 7) // 8
        blocks = (num_bytes + 31) // 32
        header_bits = struct.pack(">I", num_bits)
        out = bytearray()
        for counter in range(1, blocks + 1):
            out.extend(hashlib.sha256(bytes([counter]) + header_bits + input_string).digest())
        return bytes(out[:num_bytes])

    def reseed(
        self,
        seed: bytes | int | None = None,
        *,
        nonce: bytes = b"",
        personalization: bytes = b"",
    ) -> None:
        entropy = _normalize_seed(seed, 48)
        if not self._v:
            # Initial Instantiate (§10.1.1.2)
            seed_material = entropy + nonce + personalization
        else:
            # Subsequent Reseed (§10.1.1.3)
            seed_material = b"\x01" + self._v + entropy + personalization
        self._v = self._hash_df(seed_material, self.SEEDLEN_BITS)
        self._c = self._hash_df(b"\x00" + self._v, self.SEEDLEN_BITS)
        self._reseed_counter = 1

    def _hashgen(self, num_bytes: int) -> bytes:
        """NIST SP 800-90A §10.1.1.4 Hashgen counter-mode SHA-256 expansion."""
        blocks = (num_bytes + 31) // 32
        data_int = int.from_bytes(self._v, "big")
        out = bytearray()
        sha256 = hashlib.sha256
        for _ in range(blocks):
            out.extend(sha256(data_int.to_bytes(self.SEEDLEN_BYTES, "big")).digest())
            data_int = (data_int + 1) & _MASK_440
        return bytes(out[:num_bytes])

    def next_bytes(self, num_bytes: int, additional_input: bytes = b"") -> bytes:
        """Generate ``num_bytes`` per NIST SP 800-90A §10.1.1.4."""
        validate_byte_count(num_bytes)
        if num_bytes == 0:
            return b""

        result = bytearray()
        remaining = num_bytes
        add_in = additional_input

        while remaining > 0:
            chunk = min(remaining, self.MAX_BYTES_PER_REQUEST)
            if add_in:
                w = int.from_bytes(hashlib.sha256(b"\x02" + self._v + add_in).digest(), "big")
                v_int = (int.from_bytes(self._v, "big") + w) & _MASK_440
                self._v = v_int.to_bytes(self.SEEDLEN_BYTES, "big")
                add_in = b""

            result.extend(self._hashgen(chunk))

            # Advance internal state V = (V + H + C + reseed_counter) mod 2^440.
            h_int = int.from_bytes(hashlib.sha256(b"\x03" + self._v).digest(), "big")
            v_int = int.from_bytes(self._v, "big")
            c_int = int.from_bytes(self._c, "big")
            v_next = (v_int + h_int + c_int + self._reseed_counter) & _MASK_440
            self._v = v_next.to_bytes(self.SEEDLEN_BYTES, "big")
            self._reseed_counter += 1
            remaining -= chunk

        return bytes(result)


class HMACDRBGSHA256Generator(RandomGenerator):
    """NIST SP 800-90A Rev. 1 §10.1.2 HMAC_DRBG instantiated with HMAC-SHA-256."""

    MAX_BYTES_PER_REQUEST = 65536

    spec = GeneratorSpec(
        id="csprng_hmac_drbg",
        name="NIST HMAC_DRBG (SHA-256)",
        category="CSPRNG",
        entropy_source="HMAC-SHA-256 DRBG (SP 800-90A §10.1.2)",
        cryptographic=True,
        seedable=True,
        description=(
            "Original NIST SP 800-90A Rev. 1 HMAC_DRBG (SHA-256) with strict "
            "HMAC_DRBG_Update state transitions providing backtracking resistance."
        ),
    )

    def __init__(
        self,
        seed: bytes | int | None = None,
        nonce: bytes = b"EntropyLab-HMACDRBG",
        personalization: bytes = b"",
    ) -> None:
        self._k = b"\x00" * 32
        self._v = b"\x01" * 32
        self._reseed_counter = 0
        self.reseed(seed, nonce=nonce, personalization=personalization)

    def _hmac(self, key: bytes, msg: bytes) -> bytes:
        return hmac.digest(key, msg, "sha256")

    def _update(self, provided_data: bytes = b"") -> None:
        """NIST SP 800-90A §10.1.2.2 HMAC_DRBG_Update."""
        self._k = self._hmac(self._k, self._v + b"\x00" + provided_data)
        self._v = self._hmac(self._k, self._v)
        if provided_data:
            self._k = self._hmac(self._k, self._v + b"\x01" + provided_data)
            self._v = self._hmac(self._k, self._v)

    def reseed(
        self,
        seed: bytes | int | None = None,
        *,
        nonce: bytes = b"",
        personalization: bytes = b"",
    ) -> None:
        entropy = _normalize_seed(seed, 48)
        if self._reseed_counter == 0:
            self._k = b"\x00" * 32
            self._v = b"\x01" * 32
            self._update(entropy + nonce + personalization)
        else:
            self._update(entropy + personalization)
        self._reseed_counter = 1

    def next_bytes(self, num_bytes: int, additional_input: bytes = b"") -> bytes:
        """Generate ``num_bytes`` per NIST SP 800-90A §10.1.2.5."""
        validate_byte_count(num_bytes)
        if num_bytes == 0:
            return b""

        result = bytearray()
        remaining = num_bytes
        add_in = additional_input

        while remaining > 0:
            chunk = min(remaining, self.MAX_BYTES_PER_REQUEST)
            if add_in:
                self._update(add_in)

            out = bytearray()
            while len(out) < chunk:
                self._v = self._hmac(self._k, self._v)
                out.extend(self._v)
            result.extend(out[:chunk])

            self._update(add_in)
            add_in = b""
            self._reseed_counter += 1
            remaining -= chunk

        return bytes(result)


class CTRDRBGAES256Generator(RandomGenerator):
    """NIST SP 800-90A Rev. 1 §10.2.1 CTR_DRBG with AES-256 and Block_Cipher_df."""

    KEYLEN = 32
    OUTLEN = 16
    SEEDLEN = 48
    MAX_BYTES_PER_REQUEST = 65536

    spec = GeneratorSpec(
        id="csprng_ctr_drbg",
        name="NIST CTR_DRBG (AES-256)",
        category="CSPRNG",
        entropy_source="AES-256 CTR_DRBG (SP 800-90A §10.2.1)",
        cryptographic=True,
        seedable=True,
        description=(
            "Original NIST SP 800-90A Rev. 1 CTR_DRBG using AES-256, Block_Cipher_df "
            "derivation, and CTR_DRBG_Update forward-secrecy transitions."
        ),
    )

    def __init__(
        self,
        seed: bytes | int | None = None,
        nonce: bytes = b"EntropyLab-CTRDRBG",
        personalization: bytes = b"",
    ) -> None:
        self._key = b"\x00" * self.KEYLEN
        self._v = b"\x00" * self.OUTLEN
        self._reseed_counter = 0
        self.reseed(seed, nonce=nonce, personalization=personalization)

    @staticmethod
    def _aes_ecb(key: bytes, data: bytes) -> bytes:
        enc = Cipher(algorithms.AES(key), modes.ECB()).encryptor()
        return enc.update(data) + enc.finalize()

    @classmethod
    def _bcc(cls, key: bytes, data: bytes) -> bytes:
        """NIST SP 800-90A §10.3.3 Block Cipher Chaining (CBC-MAC with zero IV)."""
        chain = b"\x00" * 16
        enc = Cipher(algorithms.AES(key), modes.ECB()).encryptor()
        for off in range(0, len(data), 16):
            chain = enc.update(_xor_bytes(chain, data[off : off + 16]))
        return chain

    @classmethod
    def _block_cipher_df(cls, input_string: bytes, num_bytes: int) -> bytes:
        """NIST SP 800-90A §10.3.2 Block_Cipher_df derivation function."""
        s_raw = struct.pack(">II", len(input_string), num_bytes) + input_string + b"\x80"
        pad_len = (-len(s_raw)) % 16
        s_padded = s_raw + (b"\x00" * pad_len)

        k_df = bytes(range(cls.KEYLEN))
        temp = bytearray()
        counter = 0
        while len(temp) < cls.SEEDLEN:
            iv = struct.pack(">I", counter) + (b"\x00" * 12)
            temp.extend(cls._bcc(k_df, iv + s_padded))
            counter += 1

        k = bytes(temp[: cls.KEYLEN])
        x = bytes(temp[cls.KEYLEN : cls.SEEDLEN])
        out = bytearray()
        enc = Cipher(algorithms.AES(k), modes.ECB()).encryptor()
        while len(out) < num_bytes:
            x = enc.update(x)
            out.extend(x)
        return bytes(out[:num_bytes])

    def _update(self, provided_data: bytes) -> None:
        """NIST SP 800-90A §10.2.1.2 CTR_DRBG_Update."""
        v_int = int.from_bytes(self._v, "big")
        blocks = bytearray()
        enc = Cipher(algorithms.AES(self._key), modes.ECB()).encryptor()
        for _ in range(3):  # 3 * 16 == SEEDLEN (48 bytes)
            v_int = (v_int + 1) & _MASK_128
            blocks.extend(enc.update(v_int.to_bytes(16, "big")))
        temp = _xor_bytes(bytes(blocks), provided_data)
        self._key = temp[: self.KEYLEN]
        self._v = temp[self.KEYLEN : self.SEEDLEN]

    def reseed(
        self,
        seed: bytes | int | None = None,
        *,
        nonce: bytes = b"",
        personalization: bytes = b"",
    ) -> None:
        entropy = _normalize_seed(seed, 48)
        if self._reseed_counter == 0:
            self._key = b"\x00" * self.KEYLEN
            self._v = b"\x00" * self.OUTLEN
            seed_material = self._block_cipher_df(entropy + nonce + personalization, self.SEEDLEN)
        else:
            seed_material = self._block_cipher_df(entropy + personalization, self.SEEDLEN)
        self._update(seed_material)
        self._reseed_counter = 1

    def next_bytes(self, num_bytes: int, additional_input: bytes = b"") -> bytes:
        """Generate ``num_bytes`` per NIST SP 800-90A §10.2.1.5.2."""
        validate_byte_count(num_bytes)
        if num_bytes == 0:
            return b""

        result = bytearray()
        remaining = num_bytes
        add_in = additional_input

        while remaining > 0:
            chunk = min(remaining, self.MAX_BYTES_PER_REQUEST)
            if add_in:
                add_df = self._block_cipher_df(add_in, self.SEEDLEN)
                self._update(add_df)
            else:
                add_df = b"\x00" * self.SEEDLEN

            n_blocks = (chunk + 15) // 16
            v_int = int.from_bytes(self._v, "big")
            # SP 800-90A increments V before each AES block; CTR mode starts at V+1.
            start_v = ((v_int + 1) & _MASK_128).to_bytes(16, "big")
            enc = Cipher(algorithms.AES(self._key), modes.CTR(start_v)).encryptor()
            keystream = enc.update(b"\x00" * (n_blocks * 16)) + enc.finalize()
            result.extend(keystream[:chunk])

            self._v = ((v_int + n_blocks) & _MASK_128).to_bytes(16, "big")
            self._update(add_df)
            add_in = b""
            self._reseed_counter += 1
            remaining -= chunk

        return bytes(result)


def _rotl32(val: int, shift: int) -> int:
    return ((val << shift) & _MASK_32) | (val >> (32 - shift))


def chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    """Compute one 64-byte RFC 8439 §2.3 ChaCha20 keystream block in pure Python."""
    if len(key) != 32 or len(nonce) != 12:
        raise ValueError("ChaCha20 requires a 32-byte key and 12-byte nonce")

    state = [
        0x61707865,
        0x3320646E,
        0x79622D32,
        0x6B206574,
        *struct.unpack("<8I", key),
        counter & _MASK_32,
        *struct.unpack("<3I", nonce),
    ]
    w = state.copy()

    for _ in range(10):  # 10 double-rounds = 20 ChaCha rounds
        for a, b, c, d in (
            (0, 4, 8, 12),
            (1, 5, 9, 13),
            (2, 6, 10, 14),
            (3, 7, 11, 15),
            (0, 5, 10, 15),
            (1, 6, 11, 12),
            (2, 7, 8, 13),
            (3, 4, 9, 14),
        ):
            w[a] = (w[a] + w[b]) & _MASK_32
            w[d] = _rotl32(w[d] ^ w[a], 16)
            w[c] = (w[c] + w[d]) & _MASK_32
            w[b] = _rotl32(w[b] ^ w[c], 12)
            w[a] = (w[a] + w[b]) & _MASK_32
            w[d] = _rotl32(w[d] ^ w[a], 8)
            w[c] = (w[c] + w[d]) & _MASK_32
            w[b] = _rotl32(w[b] ^ w[c], 7)

    out_words = [(w[i] + state[i]) & _MASK_32 for i in range(16)]
    return struct.pack("<16I", *out_words)


class ChaCha20CSPRNGGenerator(RandomGenerator):
    """RFC 8439 ChaCha20 CSPRNG with periodic forward-secrecy rekeying."""

    REKEY_INTERVAL = 4096  # Rekey every 4 KiB so old outputs cannot be recovered.

    spec = GeneratorSpec(
        id="csprng_chacha20",
        name="ChaCha20 CSPRNG (RFC 8439)",
        category="CSPRNG",
        entropy_source="RFC 8439 ChaCha20 quarter-round cipher + automatic rekeying",
        cryptographic=True,
        seedable=True,
        description=(
            "Pure-Python RFC 8439 ChaCha20 stream CSPRNG that overwrites its key and "
            "nonce every 4 KiB to enforce backtracking resistance (forward secrecy)."
        ),
    )

    def __init__(self, seed: bytes | int | None = None) -> None:
        self._key = b""
        self._nonce = b""
        self._counter = 1
        self._since_rekey = 0
        self.reseed(seed)

    def reseed(self, seed: bytes | int | None = None) -> None:
        material = _normalize_seed(seed, 44)
        self._key = material[:32]
        self._nonce = material[32:44]
        self._counter = 1
        self._since_rekey = 0

    def _rekey(self) -> None:
        """Derive fresh (key, nonce) from next block and wipe old key state."""
        block = chacha20_block(self._key, self._counter, self._nonce)
        self._key = block[:32]
        self._nonce = block[32:44]
        self._counter = 1
        self._since_rekey = 0

    def next_bytes(self, num_bytes: int) -> bytes:
        validate_byte_count(num_bytes)
        if num_bytes == 0:
            return b""

        out = bytearray()
        while len(out) < num_bytes:
            if self._since_rekey >= self.REKEY_INTERVAL:
                self._rekey()
            block = chacha20_block(self._key, self._counter, self._nonce)
            self._counter = (self._counter + 1) & _MASK_32
            self._since_rekey += 64
            out.extend(block)

        return bytes(out[:num_bytes])
