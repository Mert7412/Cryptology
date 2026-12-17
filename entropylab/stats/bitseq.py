"""Compact packed bit-sequence container for statistical randomness testing."""

from __future__ import annotations

from functools import cached_property


class BitSequence:
    """Immutable MSB-first packed bit sequence supporting arbitrary bit lengths.

    Bit index ``0`` is the MSB of ``data[0]``; trailing padding bits beyond
    ``n_bits`` in the final byte are always zeroed.
    """

    __slots__ = ("data", "n_bits", "__dict__")

    def __init__(self, data: bytes, n_bits: int) -> None:
        if n_bits < 0:
            raise ValueError(f"n_bits must be non-negative, got {n_bits}")
        needed_bytes = (n_bits + 7) // 8
        if len(data) < needed_bytes:
            raise ValueError(f"Expected at least {needed_bytes} bytes for {n_bits} bits, got {len(data)}")

        trimmed = data[:needed_bytes]
        rem = n_bits & 7
        if rem:
            mask = (0xFF << (8 - rem)) & 0xFF
            if trimmed[-1] & (~mask & 0xFF):
                buf = bytearray(trimmed)
                buf[-1] &= mask
                trimmed = bytes(buf)

        self.data: bytes = trimmed
        self.n_bits: int = n_bits

    @classmethod
    def from_bytes(cls, data: bytes, n_bits: int | None = None) -> BitSequence:
        """Create a ``BitSequence`` from packed MSB-first bytes."""
        total = len(data) * 8 if n_bits is None else n_bits
        return cls(data, total)

    @classmethod
    def from_bitstring(cls, bits: str) -> BitSequence:
        """Create a ``BitSequence`` from an ASCII ``'0'``/``'1'`` string (whitespace ignored)."""
        cleaned = "".join(bits.split())
        if any(ch not in ("0", "1") for ch in cleaned):
            raise ValueError("Bitstring may only contain '0', '1', and whitespace")
        n_bits = len(cleaned)
        if n_bits == 0:
            return cls(b"", 0)
        pad = (-n_bits) & 7
        padded = cleaned + ("0" * pad)
        val = int(padded, 2)
        return cls(val.to_bytes(len(padded) // 8, "big"), n_bits)

    @property
    def is_byte_aligned(self) -> bool:
        return (self.n_bits & 7) == 0

    @cached_property
    def as_int(self) -> int:
        """Return exact ``n_bits``-wide unsigned integer (bit 0 = MSB of sequence)."""
        if self.n_bits == 0:
            return 0
        pad = (-self.n_bits) & 7
        return int.from_bytes(self.data, "big") >> pad

    def bit_at(self, idx: int) -> int:
        """Return bit value (0 or 1) at 0-based position ``idx``."""
        return (self.data[idx >> 3] >> (7 - (idx & 7))) & 1

    def to_list(self) -> list[int]:
        """Unpack into a list of 0/1 ints (intended for small sequences and diagnostics)."""
        out: list[int] = []
        full_bytes, rem = divmod(self.n_bits, 8)
        data = self.data
        for i in range(full_bytes):
            b = data[i]
            out.extend(
                (
                    (b >> 7) & 1,
                    (b >> 6) & 1,
                    (b >> 5) & 1,
                    (b >> 4) & 1,
                    (b >> 3) & 1,
                    (b >> 2) & 1,
                    (b >> 1) & 1,
                    b & 1,
                )
            )
        if rem:
            last = data[full_bytes]
            for s in range(7, 7 - rem, -1):
                out.append((last >> s) & 1)
        return out
