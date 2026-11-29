#!/bin/bash

set -euo pipefail

export CP2K_BIN="${CP2K_BIN:-cp2k.psmp}"

export CP2K_MPI_LAUNCHER="${CP2K_MPI_LAUNCHER:-mpirun}"
export CP2K_RANKS="${CP2K_RANKS:-4}"

export CP2K_FORGE_WORKDIR="${CP2K_FORGE_WORKDIR:-$PWD/runs/water}"

cd "$(dirname "$0")"
cp2k-forge --check --config configs/water.yaml
cp2k-forge --config configs/water.yaml
