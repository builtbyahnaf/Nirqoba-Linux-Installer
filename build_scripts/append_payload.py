#!/usr/bin/env python3
"""Append an NRQB payload and integrity footer to a Linux installer ELF.

Output layout:
    [installer ELF bytes][payload bytes][32-byte footer]
Footer (little-endian):
    8 bytes   magic 'NRQBPKG1'
    8 bytes   uint64 payload offset in the output file
    8 bytes   uint64 payload length in bytes
    8 bytes   uint64 FNV-1a 64-bit checksum of the payload bytes

Usage:
    append_payload.py <installer_elf> <payload_bin> <output_file>
"""
from __future__ import annotations

import os
import shutil
import struct
import sys

FOOTER_MAGIC = b"NRQBPKG1"
FOOTER_SIZE = 32
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
CHUNK = 1024 * 1024

# ELF header constants
ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
ET_EXEC = 2
ET_DYN = 3
EM_X86_64 = 62
EM_AARCH64 = 183
SUPPORTED_MACHINES = {
    EM_X86_64: "x86_64",
    EM_AARCH64: "aarch64",
}


def fnv1a64(data: bytes) -> int:
    h = FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def fnv1a64_file(path: str) -> tuple[int, int]:
    h = FNV_OFFSET
    size = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            size += len(chunk)
            for b in chunk:
                h ^= b
                h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h, size


def validate_installer_elf(path: str) -> str:
    """Verify the installer is a native 64-bit little-endian Linux ELF."""
    with open(path, "rb") as f:
        header = f.read(24)
    if len(header) < 24:
        raise SystemExit(f"[APPEND] Installer is too small to be an ELF: {path}")
    if header[:4] != ELF_MAGIC:
        if header[:2] == b"MZ":
            raise SystemExit(
                f"[APPEND] Refusing to package a Windows PE executable: {path}"
            )
        raise SystemExit(f"[APPEND] Installer is not an ELF file: {path}")
    ei_class, ei_data = header[4], header[5]
    if ei_class != ELFCLASS64 or ei_data != ELFDATA2LSB:
        raise SystemExit(
            f"[APPEND] Installer must be a 64-bit little-endian ELF: {path}"
        )
    e_type, e_machine = struct.unpack_from("<HH", header, 16)
    if e_type not in (ET_EXEC, ET_DYN):
        raise SystemExit(
            f"[APPEND] Installer ELF is not an executable/shared object (type {e_type}): {path}"
        )
    machine = SUPPORTED_MACHINES.get(e_machine)
    if machine is None:
        raise SystemExit(
            f"[APPEND] Unsupported ELF machine {e_machine} in installer: {path}"
        )
    print(f"[APPEND] Verified {machine} ELF64 installer: {path}")
    return machine


def append_payload(installer_path: str, payload_path: str, output_path: str) -> None:
    installer_path = os.path.abspath(installer_path)
    payload_path = os.path.abspath(payload_path)
    output_path = os.path.abspath(output_path)

    if not os.path.isfile(installer_path):
        raise SystemExit(f"[APPEND] Installer not found: {installer_path}")
    if not os.path.isfile(payload_path):
        raise SystemExit(f"[APPEND] Payload not found: {payload_path}")
    if output_path in (installer_path, payload_path):
        raise SystemExit("[APPEND] Output file must differ from both inputs.")

    validate_installer_elf(installer_path)

    with open(payload_path, "rb") as f:
        magic = f.read(4)
    if magic != b"NRQB":
        raise SystemExit(f"[APPEND] Payload does not start with NRQB magic: {payload_path}")

    checksum, payload_size = fnv1a64_file(payload_path)
    if payload_size < 8:
        raise SystemExit(f"[APPEND] Payload is too small: {payload_path}")

    installer_size = os.path.getsize(installer_path)
    offset = installer_size

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    tmp_path = output_path + ".tmp"
    try:
        with open(tmp_path, "wb") as out:
            with open(installer_path, "rb") as src:
                shutil.copyfileobj(src, out, CHUNK)
            with open(payload_path, "rb") as src:
                shutil.copyfileobj(src, out, CHUNK)
            out.write(FOOTER_MAGIC)
            out.write(struct.pack("<QQQ", offset, payload_size, checksum))
        os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    final_size = os.path.getsize(output_path)
    print(
        f"[APPEND] Wrote {output_path} ({final_size / (1024 * 1024):.2f} MB total, "
        f"payload {payload_size / (1024 * 1024):.2f} MB, FNV-1a {checksum:#018x})"
    )


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(
            "Usage: append_payload.py <installer_elf> <payload_bin> <output_file>",
            file=sys.stderr,
        )
        return 2
    append_payload(argv[1], argv[2], argv[3])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
