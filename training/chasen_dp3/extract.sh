#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
mkdir -p "$1/cache"
OPENBLAS_NUM_THREADS=1 ./scripts/train-vgm-vs "$1" ../chasen_dp3/extract
