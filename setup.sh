#!/usr/bin/env bash
set -euo pipefail

ENV_NAME=rest2art
PYTORCH3D_COMMIT=75ebeeaea0908c5527e7b1e305fbc7681382db47
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda env create -f "$REPO_DIR/environment.yml"
conda activate "$ENV_NAME"

git -C "$REPO_DIR" submodule update --init --recursive

pip install --no-deps "$REPO_DIR/submodules/sam3"
pip install -e "$REPO_DIR/submodules/co-tracker" --no-deps
pip install -e "$REPO_DIR" --no-deps

if [ "${SKIP_2DGS:-0}" != "1" ]; then
    GS="$REPO_DIR/submodules/2d-gaussian-splatting"

    if [ -z "${CUDA_HOME:-}" ]; then
        if command -v nvcc >/dev/null 2>&1; then
            CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
        else
            CUDA_HOME="$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | tail -1 || true)"
        fi
        export CUDA_HOME
    fi
    [ -n "${CUDA_HOME:-}" ] && export PATH="$CUDA_HOME/bin:$PATH"
    command -v nvcc >/dev/null 2>&1 || {
        echo "error: nvcc not found. Set CUDA_HOME, or skip with SKIP_2DGS=1." >&2
        exit 1
    }

    export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-} -include cstdint -include cfloat"
    export CXXFLAGS="${CXXFLAGS:-} -include cstdint -include cfloat"
    pip install --no-build-isolation "$GS/submodules/diff-surfel-rasterization"
    pip install --no-build-isolation "$GS/submodules/simple-knn"
    MAX_JOBS="${MAX_JOBS:-8}" pip install --no-build-isolation \
        "git+https://github.com/facebookresearch/pytorch3d.git@$PYTORCH3D_COMMIT"
fi

if [ "${SKIP_VIDEO:-0}" != "1" ]; then
    # upstream d959507 + #928/#929 (import fixes only); upstream commits up to 23fc3d4 fail on fresh install
    pip install --no-deps \
        "git+https://github.com/da-eun07/LightX2V-rest2art.git@${LIGHTX2V_REF:-7dfb7ac3bc852436cb65ae97c2b0945127b1f9a5}"
fi

echo
echo ">> Done. Activate:  conda activate ${ENV_NAME}   |   Next: set OPENAI_API_KEY"
