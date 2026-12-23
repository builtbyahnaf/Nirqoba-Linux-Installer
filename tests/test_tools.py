#!/usr/bin/env python3
"""Tests for the Linux installer build tools (embed/pack/append payload)."""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INSTALLER_ROOT = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(INSTALLER_ROOT)
BUILD_SCRIPTS = os.path.join(INSTALLER_ROOT, "build_scripts")
sys.path.insert(0, BUILD_SCRIPTS)

import append_payload  # noqa: E402
import embed_assets  # noqa: E402
import pack_payload  # noqa: E402


def make_fake_elf() -> bytes:
    """Minimal 64-byte ELF64 executable header for x86_64 little-endian."""
    ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\x00" * 8
    header = ident + struct.pack(
        "<HHIQQQIHHHHHH",
        2,  # ET_EXEC
        62,  # EM_X86_64
        1,  # EV_CURRENT
        0, 0, 0,
        0, 64, 0, 0, 64, 0, 0,
    )
    assert len(header) == 64
    return header + b"fake-elf-body"


def parse_nrqb(data: bytes) -> list[tuple[str, bytes]]:
    assert data[:4] == b"NRQB"
    (count,) = struct.unpack_from("<I", data, 4)
    offset = 8
    entries = []
    for _ in range(count):
        (path_len,) = struct.unpack_from("<H", data, offset)
        offset += 2
        path = data[offset : offset + path_len].decode("utf-8")
        offset += path_len
        (size,) = struct.unpack_from("<I", data, offset)
        offset += 4
        content = data[offset : offset + size]
        offset += size
        entries.append((path, content))
    assert offset == len(data), "trailing data in payload"
    return entries


class PackPayloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="nrqb-pack-test-")
        self.tmp = self._tmp.name
        self.pkg = os.path.join(self.tmp, "package")
        os.makedirs(self.pkg)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, content: bytes) -> None:
        path = os.path.join(self.pkg, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(content)

    def test_roundtrip_sorted_slash_paths(self) -> None:
        files = {
            "bin/nirqoba": b"\x7fELF-fake-compiler",
            "lib/std/result.nrqba": b"module result",
            "README.md": b"# Nirqoba",
            "docs/space name.txt": b"hello",
            "lib/std/collections/list.nrqba": b"module list",
        }
        for rel, content in files.items():
            self.write(rel, content)

        out = os.path.join(self.tmp, "out", "payload.bin")
        pack_payload.pack(self.pkg, out)
        with open(out, "rb") as f:
            data = f.read()

        entries = parse_nrqb(data)
        paths = [p for p, _ in entries]
        self.assertEqual(paths, sorted(paths, key=lambda p: p.encode("utf-8")))
        self.assertEqual(dict(entries), files)
        for path in paths:
            self.assertNotIn("\\", path)
            self.assertFalse(path.startswith("/"))

    def test_deterministic_output(self) -> None:
        self.write("b.txt", b"b")
        self.write("a.txt", b"a")
        out1 = os.path.join(self.tmp, "p1.bin")
        out2 = os.path.join(self.tmp, "p2.bin")
        pack_payload.pack(self.pkg, out1)
        pack_payload.pack(self.pkg, out2)
        with open(out1, "rb") as f1, open(out2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_empty_package_rejected(self) -> None:
        out = os.path.join(self.tmp, "payload.bin")
        with self.assertRaises(SystemExit):
            pack_payload.pack(self.pkg, out)
        self.assertFalse(os.path.exists(out))

    def test_output_inside_package_rejected(self) -> None:
        self.write("a.txt", b"a")
        with self.assertRaises(SystemExit):
            pack_payload.pack(self.pkg, os.path.join(self.pkg, "payload.bin"))

    def test_symlink_rejected(self) -> None:
        self.write("real.txt", b"real")
        link = os.path.join(self.pkg, "link.txt")
        try:
            os.symlink(os.path.join(self.pkg, "real.txt"), link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available")
        with self.assertRaises(SystemExit):
            pack_payload.pack(self.pkg, os.path.join(self.tmp, "payload.bin"))

    def test_validate_rel_path(self) -> None:
        for good in ("bin/nirqoba", "lib/std/result.nrqba", "docs/a b.txt"):
            pack_payload.validate_rel_path(good)
        for bad in ("", "/abs", "a\\b", "../x", "a/../b", "a//b", "a/", "a/./b", "a\x00b"):
            with self.assertRaises(SystemExit, msg=bad):
                pack_payload.validate_rel_path(bad)


class AppendPayloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="nrqb-append-test-")
        self.tmp = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, name: str, data: bytes) -> str:
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def _payload(self, content: bytes = b"NRQB") -> bytes:
        return content + struct.pack("<I", 1) + struct.pack("<H", 3) + b"a/b" + struct.pack("<I", 2) + b"hi"

    def test_append_layout_and_checksum(self) -> None:
        elf = make_fake_elf()
        payload = self._payload()
        installer = self._write("installer", elf)
        payload_path = self._write("payload.bin", payload)
        out = os.path.join(self.tmp, "bundled")

        append_payload.append_payload(installer, payload_path, out)
        with open(out, "rb") as f:
            data = f.read()

        self.assertTrue(data.startswith(elf))
        self.assertEqual(len(data), len(elf) + len(payload) + 32)
        footer = data[-32:]
        self.assertEqual(footer[:8], b"NRQBPKG1")
        offset, length, checksum = struct.unpack("<QQQ", footer[8:])
        self.assertEqual(offset, len(elf))
        self.assertEqual(length, len(payload))
        self.assertEqual(checksum, append_payload.fnv1a64(payload))
        self.assertEqual(data[offset : offset + length], payload)
        self.assertTrue(os.access(out, os.X_OK))
        # Published reference value for FNV-1a 64 of "hello".
        self.assertEqual(
            append_payload.fnv1a64(b"hello"),
            0xA430D84680AABD0B,
        )

    def test_rejects_pe_executable(self) -> None:
        pe = self._write("nirqoba.exe", b"MZ" + b"\x00" * 200)
        payload = self._write("payload.bin", self._payload())
        out = os.path.join(self.tmp, "out")
        with self.assertRaises(SystemExit):
            append_payload.append_payload(pe, payload, out)
        self.assertFalse(os.path.exists(out))

    def test_rejects_non_elf(self) -> None:
        bad = self._write("installer", b"#!/bin/sh\necho nope\n")
        payload = self._write("payload.bin", self._payload())
        with self.assertRaises(SystemExit):
            append_payload.append_payload(bad, payload, os.path.join(self.tmp, "out"))

    def test_rejects_bad_payload_magic(self) -> None:
        elf = self._write("installer", make_fake_elf())
        payload = self._write("payload.bin", b"NOPE" + b"\x00" * 64)
        with self.assertRaises(SystemExit):
            append_payload.append_payload(elf, payload, os.path.join(self.tmp, "out"))

    def test_rejects_same_output_as_input(self) -> None:
        elf = self._write("installer", make_fake_elf())
        payload = self._write("payload.bin", self._payload())
        with self.assertRaises(SystemExit):
            append_payload.append_payload(elf, payload, elf)


class EmbedAssetsTests(unittest.TestCase):
    def test_generation_matches_assets_and_version_is_synced(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nrqb-embed-test-") as tmp:
            embed_assets.generate(os.path.join(INSTALLER_ROOT, "assets"), tmp)
            with open(os.path.join(tmp, "embedded_assets.hpp"), encoding="utf-8") as f:
                header = f.read()
            with open(os.path.join(tmp, "embedded_assets.cpp"), encoding="utf-8") as f:
                cpp = f.read()

        for symbol in (
            "kVersion", "kLicenseText", "kLicenseSize", "kLogoPng", "kLogoPngSize",
            "kFontLight", "kFontLightSize", "kFontRegular", "kFontRegularSize",
            "kFontSemiBold", "kFontSemiBoldSize", "kFontWordmarkLambda",
            "kFontWordmarkLambdaSize",
        ):
            self.assertIn(f" {symbol}", header)

        with open(os.path.join(INSTALLER_ROOT, "assets", "version.txt"), encoding="utf-8") as f:
            version = f.read().strip()
        self.assertIn(f'const char kVersion[] = "{version}";', cpp)

        # The installer version must track the compiler release label.
        cmake_path = os.path.join(REPO_ROOT, "CMakeLists.txt")
        if os.path.isfile(cmake_path):
            with open(cmake_path, encoding="utf-8") as f:
                cmake = f.read()
            self.assertIn(f'set(NIRQOBA_VERSION_LABEL "{version}")', cmake)

        for const, name in (
            ("kLicenseSize", "LICENSE.txt"),
            ("kLogoPngSize", "logo/nirqoba-official-logo-1024.png"),
            ("kFontLightSize", "fonts/Jost/static/Jost-Light.ttf"),
            ("kFontRegularSize", "fonts/Jost/static/Jost-Regular.ttf"),
            ("kFontSemiBoldSize", "fonts/Jost/static/Jost-Medium.ttf"),
            ("kFontWordmarkLambdaSize", "fonts/Jura/static/Jura-Medium.ttf"),
        ):
            expected = os.path.getsize(os.path.join(INSTALLER_ROOT, "assets", name))
            symbol = f"const size_t {const} = {expected};"
            self.assertTrue(symbol in cpp, f"missing generated size symbol: {symbol}")

    def test_missing_assets_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nrqb-embed-test-") as tmp:
            assets = os.path.join(tmp, "assets")
            os.makedirs(assets)
            with self.assertRaises(SystemExit):
                embed_assets.generate(assets, os.path.join(tmp, "out"))


@unittest.skipUnless(shutil.which("dpkg-deb"), "dpkg-deb is required for .deb tests")
class DebPackageTests(unittest.TestCase):
    def test_build_deb_layout_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nrqb-deb-test-") as tmp:
            pkg = os.path.join(tmp, "package")
            os.makedirs(os.path.join(pkg, "bin"))
            os.makedirs(os.path.join(pkg, "lib", "std"))
            compiler = os.path.join(pkg, "bin", "nirqoba")
            with open(compiler, "wb") as f:
                f.write(make_fake_elf())
            os.chmod(compiler, 0o755)
            with open(os.path.join(pkg, "VERSION"), "w", encoding="utf-8") as f:
                f.write("9.9.9-test\n")
            out = os.path.join(tmp, "dist")
            proc = subprocess.run(
                [
                    "bash", os.path.join(BUILD_SCRIPTS, "build_deb.sh"),
                    "--package-dir", pkg,
                    "--out", out,
                    "--version", "9.9.9-test",
                    "--arch", "amd64",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            deb = os.path.join(out, "nirqoba_9.9.9-test_amd64.deb")
            self.assertTrue(os.path.isfile(deb), proc.stdout + proc.stderr)
            meta = subprocess.run(
                ["dpkg-deb", "-f", deb],
                check=True, capture_output=True, text=True,
            ).stdout
            self.assertIn("Package: nirqoba", meta)
            self.assertIn("Version: 9.9.9-test", meta)
            self.assertIn("Architecture: amd64", meta)
            self.assertIn(
                "Depends: libc6, libgcc-s1, libssl-dev, zlib1g, g++ | clang", meta
            )
            contents = subprocess.run(
                ["dpkg-deb", "-c", deb],
                check=True, capture_output=True, text=True,
            ).stdout
            self.assertIn("./opt/nirqoba/bin/nirqoba", contents)
            self.assertIn("./opt/nirqoba/lib/std/", contents)
            self.assertIn("./usr/bin/nirqoba -> /opt/nirqoba/bin/nirqoba", contents)
            self.assertIn(
                "./usr/share/icons/hicolor/512x512/apps/nirqoba.png", contents
            )
            self.assertIn("./usr/share/doc/nirqoba/copyright", contents)

if __name__ == "__main__":
    unittest.main(verbosity=2)
