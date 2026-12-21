#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/notebooks/run.sh [DATA_DIRECTORY]

Build and run the Marimo notebook server. DATA_DIRECTORY defaults to the
repository's notebooks directory. Its mars_test_set and mars_test_result
subdirectories are mounted into the container; they are created if absent.
Notebook files are mounted from the repository so edits persist on the host.

Environment: NOTEBOOK_IMAGE (default localhost/snaps-notebooks:latest),
NOTEBOOK_PORT (default 2718), NOTEBOOK_BIND (default 127.0.0.1).
EOF
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# > 1 )); then usage >&2; exit 2; fi
command -v podman >/dev/null || { echo 'Podman is required.' >&2; exit 1; }
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
data_dir=${1:-"$repo/notebooks"}
mkdir -p -- "$data_dir/mars_test_set" "$data_dir/mars_test_result"
data_dir=$(cd -- "$data_dir" && pwd -P)
image=${NOTEBOOK_IMAGE:-localhost/snaps-notebooks:latest}
port=${NOTEBOOK_PORT:-2718}
bind=${NOTEBOOK_BIND:-127.0.0.1}

if ! podman image exists localhost/shiftx2:1.13; then
    podman build --platform linux/amd64 -t localhost/shiftx2:1.13 \
        -f "$repo/scripts/shiftx2/Containerfile" "$repo/scripts/shiftx2"
fi
if ! podman image exists localhost/mars:1.2; then
    MARS_IMAGE=localhost/mars:1.2 "$repo/scripts/mars/mars-podman" build
fi
podman build --platform linux/amd64 -t "$image" -f "$repo/scripts/notebooks/Containerfile" "$repo"
exec podman run --platform linux/amd64 --rm --userns=keep-id \
    --user "$(id -u):$(id -g)" \
    -p "$bind:$port:2718" \
    -v "$repo/notebooks:/app/notebooks:Z" \
    -v "$data_dir/mars_test_set:/app/notebooks/mars_test_set:Z" \
    -v "$data_dir/mars_test_result:/app/notebooks/mars_test_result:Z" \
    "$image"
