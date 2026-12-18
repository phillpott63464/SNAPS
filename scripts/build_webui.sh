rm -rf ./dist ./python/public/* ./build ./web_ui/
mkdir ./python/public
./scripts/build_pynmrstar_wasm.sh
./scripts/build_tornado_wasm.sh
uv run python -m build --wheel
cp ./dist/* ./python/public/
uv run marimo export html-wasm python/webui.py -o ./web_ui/ --mode edit

