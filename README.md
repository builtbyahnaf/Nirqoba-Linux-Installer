# Nirqoba Linux Installer

Native Linux (X11 + Cairo) installer for the Nirqoba compiler, using the
NIRQOBA brand system from `assets/DESIGN.md` (1550x850 frameless dark-navy
wizard with sidebar, title bar, Welcome / License / Options / Installing /
Finish pages, slide transitions, modals, folder picker, and a cancellable
installation worker).

This directory is an independent clone of the Nirqoba-Linux-Installer
repository. The Linux compiler overlay scripts build against the parent
Project-Nirqoba tree when it is checked out alongside this repository.

The installer renders the official brand mark from
`assets/logo/nirqoba-official-logo.svg` (rasterized faithfully at 1024 px for
embedding, and 512 px for the Debian package icon) along with the Jost and Jura
typography defined in `assets/DESIGN.md`. The logo is cached as pre-scaled
surfaces at runtime, so the wizard redraws without per-frame high-quality
scaling.

## Layout

```
.
├── assets/                  Brand guide, Jost/Jura fonts, logo files, licenses, version.txt
├── build_scripts/
│   ├── embed_assets.py      Generates build/generated/embedded_assets.{hpp,cpp}
│   ├── pack_payload.py      Deterministic Linux NRQB payload packer
│   ├── append_payload.py    Appends payload + 32-byte FNV-1a footer to the ELF
│   ├── build_installer.sh   Compiles the X11/Cairo installer
│   ├── stage_package.sh     Stages compiler ELF, runtime, stdlib, docs, examples
│   ├── build_deb.sh         Builds the .deb variant from the staged payload
│   └── ...                  Linux compiler/runtime build scripts (see below)
├── src/
│   ├── installer_main.cpp   X11 + Cairo UI (pages, widgets, modals, worker)
│   ├── installer_engine.*   Validation, extraction, PATH, uninstaller
│   ├── installer_sanity.*   Post-install feature sanity check runner
│   ├── sanity_programs.hpp  Embedded .nrqba programs used by the sanity check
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

### Debian package variant (.deb)

Build a Debian package from the same staged compiler payload:

```
make -C linux_installer deb \
  COMPILER_BIN=/path/to/nirqoba \
  RUNTIME_DIR=/path/to/linux-runtime
```

The result is `linux_installer/dist/nirqoba_<version>_<arch>.deb` (for example
`nirqoba_1.1-stable_amd64.deb`). It installs the staged tree to `/opt/nirqoba`,
adds `/usr/bin/nirqoba` as a symlink to `/opt/nirqoba/bin/nirqoba`, and installs
the official 512 px brand mark as the package icon. The version comes from
`assets/version.txt`; the architecture is derived from the staged compiler ELF.
`build_deb.sh` needs `dpkg-deb` and uses `fakeroot` only if the local `dpkg-deb`
lacks `--root-owner-group`. The package declares its runtime and link
dependencies (`libssl-dev`, `zlib1g`, glibc/libgcc, and a C++ driver) so an
installed compiler can build programs on the target machine.

### Command-line installation and verification

The GUI installs and then runs the feature sanity check automatically. The same
steps are available from a terminal without an X11 display:

```
# Install without opening a window (runs the sanity check afterwards):
./NirqobaSetup --install /opt/nirqoba
./NirqobaSetup --install "$HOME/.local/share/nirqoba" --per-user --no-path

# Verify an existing installation by compiling and running embedded programs:
./NirqobaSetup --verify /opt/nirqoba
```

- `--install <dir>` extracts the payload, configures PATH/uninstaller, and runs
  the sanity check; it exits non-zero if any check fails.
- `--no-path` skips PATH/shell-profile changes for that install.
- `--per-user` registers per-user PATH and uninstaller entries instead of
  system-wide ones (default mirrors the GUI: per-user unless elevated).
- `--verify <dir>` needs no payload and checks an already-installed tree.
- `--payload <file>` still selects an external NRQB payload when needed.

### Feature sanity check

After extraction (or on `--verify`), the installer runs 11 checks against the
installed `bin/nirqoba` in a temporary directory that is removed afterwards:

1. compiler startup (`nirqoba --version`)
2. core language
3. async runtime
4. standard library data/string/path APIs
5. standard library OS APIs (env, fs, file, time, process)
6. C FFI (structs by value, variadics, libc calls)
7. SQLite shim (queries, FTS5, JSON)
8. image shim (PNG decode and pixel access)
9. audio shim (WAV synthesis, headless playback/PCM mixing)
10. font shim (TrueType loading, metrics, rasterization, text bitmaps)
11. debug runtime (`--debug-enabled`, explicit memory, GC)

Each check compiles and runs a small `.nrqba` program, with per-process
timeouts and cancellation. The runner verifies the compiler executable, runtime
archives, bundled standard library, and the bundled font are present first, and
prints a `[PASS]`/`[FAIL]` line per feature. If any check fails during
`--install`, the install reports the failing feature and exits non-zero; the
extracted files remain in place for diagnosis.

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

See `../TODO_FOR_LINUX.md` in the parent Project-Nirqoba tree for the validated
state and exact commands of the Linux native compiler variant.
`build_scripts/build_linux_compiler.sh` configures the main
repository directly for Linux and publishes the compiler plus the runtime and
opt-in shim archives (`libnirqoba_runtime*.a`,
`libnirqoba_{sqlite,image,audio,font}.a`) into `dist/linux` and
`dist/linux-runtime`, ready for `make package`.
