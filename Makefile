# =============================================================================
# Nirqoba Linux Installer - Makefile
# Run from linux_installer/ (or: make -C linux_installer <target>).
# =============================================================================
INSTALLER_ROOT := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
BUILD_DIR ?= $(INSTALLER_ROOT)/build
DIST_DIR ?= $(INSTALLER_ROOT)/dist
PYTHON ?= python3
CXX ?= g++

# Linux compiler artifacts produced by build_scripts/build_linux_compiler.sh
COMPILER_BIN ?= $(INSTALLER_ROOT)/dist/linux/bin/nirqoba
RUNTIME_DIR ?= $(INSTALLER_ROOT)/dist/linux-runtime
STAGE_ARGS ?=
PACKAGE_VERSION := $(shell tr -d ' \t\r\n' < $(INSTALLER_ROOT)/assets/version.txt)

.PHONY: all installer stage payload package deb test tools-test engine-test clean check

all: installer

# Native X11 + Cairo installer without an embedded payload (use --payload).
installer:
	BUILD_DIR=$(BUILD_DIR) DIST_DIR=$(DIST_DIR) bash $(INSTALLER_ROOT)/build_scripts/build_installer.sh

# Stage bin/nirqoba, Linux runtime archives, lib/std, examples, docs.
stage:
	bash $(INSTALLER_ROOT)/build_scripts/stage_package.sh \
		--bin "$(COMPILER_BIN)" --runtime-dir "$(RUNTIME_DIR)" \
		--out "$(DIST_DIR)/package" $(STAGE_ARGS)

# Deterministic NRQB payload from dist/package.
payload: stage
	$(PYTHON) $(INSTALLER_ROOT)/build_scripts/pack_payload.py \
		"$(DIST_DIR)/package" "$(DIST_DIR)/payload.bin"

# Full self-contained installer: plain ELF + appended payload + footer.
package: payload
	BUILD_DIR=$(BUILD_DIR) DIST_DIR=$(DIST_DIR) bash $(INSTALLER_ROOT)/build_scripts/build_installer.sh
	$(PYTHON) $(INSTALLER_ROOT)/build_scripts/append_payload.py \
		"$(BUILD_DIR)/NirqobaSetup" "$(DIST_DIR)/payload.bin" \
		"$(DIST_DIR)/NirqobaSetup"
	@echo "[MAKE] Self-contained installer: $(DIST_DIR)/NirqobaSetup ($(PACKAGE_VERSION))"

# Debian package variant of the staged compiler payload.
deb: stage
	bash $(INSTALLER_ROOT)/build_scripts/build_deb.sh \
		--package-dir "$(DIST_DIR)/package" --out "$(DIST_DIR)" \
		--version "$(PACKAGE_VERSION)"
	@echo "[MAKE] Debian package: $(DIST_DIR)/nirqoba_$(PACKAGE_VERSION)_*.deb"

# Python tests for the build tooling + C++ engine self-test on Linux.
tools-test:
	$(PYTHON) -m unittest discover -s $(INSTALLER_ROOT)/tests -p "test_*.py" -v

engine-test:
	@mkdir -p "$(BUILD_DIR)"
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I "$(INSTALLER_ROOT)/src" \
		"$(INSTALLER_ROOT)/tests/engine_selftest.cpp" \
		"$(INSTALLER_ROOT)/src/installer_engine.cpp" \
		"$(INSTALLER_ROOT)/src/installer_sanity.cpp" \
		-o "$(BUILD_DIR)/engine_selftest"
	"$(BUILD_DIR)/engine_selftest"

test: tools-test
	@if [ "$$(uname -s)" = "Linux" ]; then \
		$(MAKE) engine-test; \
	else \
		echo "[TEST] Skipping engine_selftest (requires Linux); run 'make engine-test' on Linux."; \
	fi

check: test
	@if [ "$$(uname -s)" = "Linux" ] && [ -x "$(DIST_DIR)/NirqobaSetup" ]; then \
		"$(DIST_DIR)/NirqobaSetup" --version; \
	fi

clean:
	rm -rf "$(BUILD_DIR)"
	rm -f "$(DIST_DIR)/NirqobaSetup" "$(DIST_DIR)/payload.bin"
	rm -f "$(DIST_DIR)"/nirqoba_*.deb
	rm -rf "$(DIST_DIR)/package"
