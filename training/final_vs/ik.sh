#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out=$(realpath -e "$1")
shift
exec docker run --rm --network none --user "$(id -u):$(id -g)" -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/kata:/app:/app/tools:/project:/opt/kata-pin/lib/python3.12/site-packages \
 -v "$PWD:/kata:ro" -v "$PWD/assets/sadocomplete:/sadocomplete:ro" -v "$PWD/assets/reference:/app/deployments/anchorreplay_sadocupyakan_v2:ro" \
 -v "$out:/work" -w /work --entrypoint python3 kata-reference-ik:v1 -B -u "/kata/training/final_vs/$1.py" "${@:2}"
