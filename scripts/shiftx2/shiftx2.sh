#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || $1 == -h || $1 == --help ]]; then
    echo "Usage: shiftx2 pdb.pdb" >&2
    [[ $# -eq 1 && ( $1 == -h || $1 == --help ) ]] && exit 0
    exit 2
fi

input=$(realpath -e -- "$1")
[[ -f $input && -r $input ]] || { echo "Cannot read PDB file: $1" >&2; exit 1; }
script_dir=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
image=localhost/shiftx2:1.13

if [[ ${SNAPS_LOCAL_TOOLS:-0} != 1 ]]; then
    command -v podman >/dev/null || { echo 'Podman is required.' >&2; exit 1; }
fi
if [[ ${SNAPS_LOCAL_TOOLS:-0} != 1 ]] && ! podman image exists "$image"; then
    podman build -t "$image" -f "$script_dir/Containerfile" "$script_dir" >&2
fi

# Use simple names internally: the legacy scripts do not quote file paths.
work_dir=$(mktemp -d)
trap 'rm -rf -- "$work_dir"' EXIT
cp -- "$input" "$work_dir/input.pdb"
if [[ ${SNAPS_LOCAL_TOOLS:-0} == 1 ]]; then
    PATH="/opt/shiftx2-python/bin:$PATH" python /opt/shiftx2/shiftx2.py \
        -i "$work_dir/input.pdb" -o "$work_dir/prediction.csv" 2>&1 | tee "$work_dir/run.log" >&2
else
    timeout_args=()
    if [[ -n ${SHIFTX2_TIMEOUT_SECONDS:-} ]]; then
        timeout_args=(--timeout "$SHIFTX2_TIMEOUT_SECONDS")
    fi
    podman run --rm --userns=keep-id "${timeout_args[@]}" -v "$work_dir:/work:Z" "$image" \
        -i /work/input.pdb -o /work/prediction.csv 2>&1 | tee "$work_dir/run.log" >&2
fi

# SHIFTX2 sometimes exits successfully even when prediction fails.
if [[ ! -s $work_dir/prediction.csv ]] || grep -Eiq 'not generated' "$work_dir/run.log"; then
    echo 'SHIFTX2 prediction failed; see the log above.' >&2
    exit 1
fi
if grep -Eiq 'error|only SHIFTX' "$work_dir/run.log"; then
    if [[ ${SHIFTX2_ALLOW_SHIFTX_PLUS:-0} != 1 ]] ||
        ! grep -Fq "SHIFTX2 is calculating with only SHIFTX+'s prediction results" "$work_dir/run.log"; then
        echo 'SHIFTX2 prediction failed; see the log above.' >&2
        exit 1
    fi
    echo 'Using structure-only SHIFTX+ predictions.' >&2
fi
cat -- "$work_dir/prediction.csv"
