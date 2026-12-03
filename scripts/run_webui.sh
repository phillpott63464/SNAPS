rm -rf ./dist ./python/public/* ./build ./web_ui/
./scripts/build_pynmrstar_wasm.sh
uv run python -m build --wheel
cp ./dist/* ./python/public/
uv run marimo export html-wasm python/webui.py -o ./web_ui/ --mode run
uv run python -m http.server --directory ./web_ui/

