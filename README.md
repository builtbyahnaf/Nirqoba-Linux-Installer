# Nirqoba Linux Installer

Native Linux (X11 + Cairo) installer for the Nirqoba compiler, reproducing the
Windows installer UI (1550x850 frameless dark-navy wizard with sidebar, title
bar, Welcome / License / Options / Installing / Finish pages, slide transitions,
modals, folder picker, and a cancellable installation worker).

All Linux installer sources, build tooling, tests, and the Linux compiler
overlay live in this directory.

## Layout

```
linux_installer/
├── assets/                  Selawik fonts (+ OFL), logo PNG, LICENSE, version.txt
├── build_scripts/
│   ├── embed_assets.py      Generates build/generated/embedded_assets.{hpp,cpp}
│   ├── pack_payload.py      Deterministic Linux NRQB payload packer
│   ├── append_payload.py    Appends payload + 32-byte FNV-1a footer to the ELF
│   ├── build_installer.sh   Compiles the X11/Cairo installer
│   ├── stage_package.sh     Stages compiler ELF, runtime, stdlib, docs, examples
│   └── ...                  Linux compiler/runtime build scripts (see below)
├── src/
│   ├── installer_main.cpp   X11 + Cairo UI (pages, widgets, modals, worker)
│   ├── installer_engine.*   Validation, extraction, PATH, uninstaller
│   ├── payload_reader.*     mmap-based embedded payload reader
│   └── text_renderer.*      stb_truetype text into Cairo
├── tests/                   Python tooling tests + C++ engine self-test
├── third_party/stb/         stb_truetype.h (vendored)
├── Makefile
└── README.md
```

## Building the installer (Linux)

Dependencies (Debian/Ubuntu names):

```
sudo apt install build-essential pkg-config libcairo2-dev libx11-dev python3
```

Build the installer without a payload (use `--payload dist/payload.bin` when
testing):

```
make -C linux_installer installer
./linux_installer/dist/NirqobaSetup --version
./linux_installer/dist/NirqobaSetup --check-payload --payload linux_installer/dist/payload.bin
```

Build a self-contained installer (requires the Linux compiler and runtime
archives to have been built first, see "Linux compiler" below):

```
make -C linux_installer package
./linux_installer/dist/NirqobaSetup --check-payload
```

`make -C linux_installer stage`, `payload`, and `package` accept overrides:

```
make -C linux_installer package \
  COMPILER_BIN=/path/to/nirqoba \
  RUNTIME_DIR=/path/to/linux-runtime
```

### Payload gating

`stage_package.sh` and `append_payload.py` refuse to package anything that is not
a 64-bit little-endian Linux ELF executable. A Windows PE (`nirqoba.exe`,
`MZ` header) is explicitly rejected; the payload can never silently ship the
Windows compiler.

## Payload format

Raw NRQB payload (all integers little-endian):

```
4 bytes    "NRQB"
4 bytes    uint32 file count
per file, sorted by UTF-8 path bytes:
  2 bytes  uint16 relative path length
  N bytes  UTF-8 relative path with '/' separators
  4 bytes  uint32 file size
  M bytes  file bytes
```

Bundled installer layout:

```
[installer ELF][NRQB payload][32-byte footer]
footer: "NRQBPKG1" | uint64 payload offset | uint64 payload length | uint64 FNV-1a 64 checksum
```

`PayloadReader` verifies the footer bounds and checksum via `mmap`. At install
time the engine validates every path (no absolute paths, `..`, control
characters, or invalid UTF-8), extracts into a private staging directory beside
the destination, applies executable mode to `bin/*`, `*.sh`, and `*.run`, and
commits with an atomic rename (replacing an existing installation through a
same-parent backup rename).

## Install behavior on Linux

- Default root: `/opt/nirqoba` when launched as root (system install), or
  `~/.local/share/nirqoba` for a per-user install. Non-root launches default to
  per-user.
- PATH:
  - System: `/etc/profile.d/nirqoba.sh` plus `/usr/local/bin/nirqoba` symlink.
  - Per-user: a managed block in `~/.profile`, `~/.bashrc`, and (if present)
    `~/.zshrc`, plus a `~/.local/bin/nirqoba` symlink.
- Uninstaller: `<install_root>/uninstall.sh` (interactive prompt, or `--yes`)
  and a `nirqoba-uninstall.desktop` entry in the applications directory.

## Tests

```
make -C linux_installer test           # tooling tests + engine self-test on Linux
make -C linux_installer tools-test     # Python tooling tests only
make -C linux_installer engine-test    # C++ engine self-test (Linux only)
```

The installer is developed on Windows as well; on non-Linux hosts only the
tooling tests run, and the Linux sources/BLAS links must be verified on a Linux
machine (for example the VMware VM used for acceptance testing).

## Linux compiler

See `docs/LINUX_PORT.md` (or the compiler build scripts section below) for the
state and exact commands of the Linux native compiler variant.
