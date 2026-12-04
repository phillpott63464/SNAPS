# Set these to match the Pyodide runtime used by your app.

TORNADO_VERSION=6.6.2
PYODIDE_BUILD_VERSION=0.39.2

uv venv --clear --python 3.14 .venv-pyodide-build
uv pip install --python .venv-pyodide-build/bin/python \
  "pyodide-build==$PYODIDE_BUILD_VERSION"

PYODIDE=.venv-pyodide-build/bin/pyodide
"$PYODIDE" xbuildenv version

mkdir -p .build/tornado-src
uv run pip download \
  --no-deps --no-binary=:all: \
  "tornado==$TORNADO_VERSION" \
  --dest .build/tornado-src

tar -xzf .build/tornado-src/tornado-*.tar.gz \
  -C .build/tornado-src

"$PYODIDE" build .build/tornado-src/tornado-*
