"""Checksum utilities for UCM DeepInfer integration (FR-03 / Appendix B.1 / U-P1-04).

Exact frozen `tag` formats (Appendix B.1):
- crc32c  -> "crc32c:<8 lowercase hex>"   (RFC 3720: b"123456789" -> "crc32c:e3069283")
- xxh3_64 -> "xxh3_64:<16 lowercase hex>" (P1-ext; raises CHECKSUM_ALGO_UNSUPPORTED if xxhash unavailable)
- sha256  -> "sha256:<64 lowercase hex>"
- none    -> ""
"""

from __future__ import annotations

import hashlib

from ucm.integration.deepinfer.spi import (
    ERR_CHECKSUM_ALGO_UNSUPPORTED,
    ERR_INVALID_CONFIG,
    SpiError,
)

SUPPORTED_CHECKSUM_ALGOS: frozenset[str] = frozenset({"crc32c", "xxh3_64", "sha256", "none"})

# Castagnoli reversed polynomial 0x82F63B78 (RFC 3720 / iSCSI / NVMe / ext4)
_CRC32C_POLY = 0x82F63B78


def _build_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ _CRC32C_POLY
            else:
                crc >>= 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE: tuple[int, ...] = _build_crc32c_table()

try:
    import xxhash as _xxhash  # type: ignore[import-not-found]
except ImportError:
    _xxhash = None


def crc32c(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    """Compute CRC32C (Castagnoli) returning unsigned 32-bit int.

    Known answer (RFC 3720): crc32c(b"123456789") == 0xE3069283.
    """
    crc = (~init) & 0xFFFFFFFF
    table = _CRC32C_TABLE
    for b in data:
        crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


def crc32c_hex(data: bytes | bytearray | memoryview) -> str:
    return f"{crc32c(data):08x}"


def is_checksum_algo_available(algo: str) -> bool:
    if algo not in SUPPORTED_CHECKSUM_ALGOS:
        return False
    if algo == "xxh3_64":
        return _xxhash is not None
    return True


def require_checksum_algo_available(algo: str) -> None:
    if algo not in SUPPORTED_CHECKSUM_ALGOS:
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"Unsupported block_checksum_algo={algo!r}; expected one of {sorted(SUPPORTED_CHECKSUM_ALGOS)}",
            fail_closed=True,
        )
    if algo == "xxh3_64" and _xxhash is None:
        raise SpiError(
            ERR_CHECKSUM_ALGO_UNSUPPORTED,
            "block_checksum_algo='xxh3_64' is P1-ext and requires 'xxhash' package (not installed); refusing silent fallback.",
            fail_closed=True,
        )


def compute_checksum(data: bytes | bytearray | memoryview, algo: str) -> str:
    """Compute checksum tag for `data` per Appendix B.1 exact format."""
    require_checksum_algo_available(algo)
    if algo == "crc32c":
        return f"crc32c:{crc32c_hex(data)}"
    if algo == "sha256":
        return f"sha256:{hashlib.sha256(data).hexdigest()}"
    if algo == "xxh3_64":
        assert _xxhash is not None
        return f"xxh3_64:{_xxhash.xxh3_64_hexdigest(data)}"
    if algo == "none":
        return ""
    raise SpiError(ERR_INVALID_CONFIG, f"Unknown checksum algo: {algo!r}", fail_closed=True)


def verify_checksum(data: bytes | bytearray | memoryview, algo: str, expected_tag: str) -> bool:
    """Verify `data` against `expected_tag`.

    For `none`, validates expected_tag == "" (index self_sha256 is still verified separately).
    """
    require_checksum_algo_available(algo)
    if algo == "none":
        return expected_tag == ""
    actual = compute_checksum(data, algo)
    return actual == expected_tag
