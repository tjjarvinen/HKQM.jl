#!/usr/bin/env bash
# Run from the package root. Other HKQM_RING_* overrides pass through.
set -euo pipefail

case "${1:-}" in
    rhf) method=(--rhf) ;;
    b3lyp) method=() ;;
    *) echo "Usage: $0 rhf|b3lyp ELEMENTS [example flags]" >&2; exit 2 ;;
esac
export HKQM_RING_ELEMENTS="${2:?Specify the elements per axis}"
export HKQM_RING_FUNCTIONAL=b3lyp
shift 2
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
exec /usr/bin/time -v julia --project --threads="${HKQM_RING_THREADS:-8}" \
    development/examples/magnetic-ring-m9.jl "${method[@]}" "$@"
