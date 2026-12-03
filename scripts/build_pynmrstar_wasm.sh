# Set these to match the Pyodide runtime used by your app.
PYNMRSTAR_VERSION=3.6.2
PYODIDE_BUILD_VERSION=0.39.2

uv venv --clear --python 3.14 .venv-pyodide-build
uv pip install --python .venv-pyodide-build/bin/python "pyodide-build==0.39.4"

PYODIDE=.venv-pyodide-build/bin/pyodide
"$PYODIDE" xbuildenv version
"$PYODIDE" config get emscripten_version
"$PYODIDE" config get rust_toolchain

RUST_TOOLCHAIN=$("$PYODIDE" config get rust_toolchain)
rustup toolchain install "$RUST_TOOLCHAIN"
rustup target add wasm32-unknown-emscripten --toolchain "$RUST_TOOLCHAIN"

# Use "$PYODIDE" for the remaining pyodide commands too.
# Fetch the release source from PyPI, not a Git clone.
mkdir -p .build/pynmrstar-src
uv run pip download \
  --no-deps --no-binary=:all: \
  "pynmrstar==$PYNMRSTAR_VERSION" \
  --dest .build/pynmrstar-src

tar -xzf .build/pynmrstar-src/pynmrstar-*.tar.gz \
  -C .build/pynmrstar-src

RUSTUP_TOOLCHAIN="$RUST_TOOLCHAIN" "$PYODIDE" build .build/pynmrstar-src/pynmrstar-*
