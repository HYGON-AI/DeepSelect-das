#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

# Repair a DeepSelect HIP wheel with auditwheel.
# Usage: manylinux_repair.sh [input-directory=dist] [output-directory=dist-manylinux]

set -Eeuo pipefail

IN_DIR="${1:-dist}"
OUT_DIR="${2:-dist-manylinux}"
DTK_ROOT="${DTK_ROOT:-${DTK_PATH:-/opt/dtk}}"

if [[ -f "${DTK_ROOT}/env.sh" ]]; then
    # DTK env.sh uses variables that may be unset before it is sourced.
    set +u
    # shellcheck disable=SC1091
    source "${DTK_ROOT}/env.sh"
    set -u
fi

python3 -m pip install --no-cache-dir auditwheel patchelf

TORCH_LOCATION="$(python3 -m pip show torch | sed -n 's/^Location: //p')"
if [[ -z "${TORCH_LOCATION}" ]]; then
    echo "ERROR: torch is not installed in the current Python environment" >&2
    exit 1
fi
TORCH_LIB="${TORCH_LOCATION}/torch/lib"

library_paths=(
    "${TORCH_LIB}"
    "${DTK_ROOT}/lib"
    "${DTK_ROOT}/lib64"
    "/opt/intel/mkl/lib/intel64_lin"
)
ld_library_path=""
for path in "${library_paths[@]}"; do
    if [[ -d "${path}" ]]; then
        ld_library_path="${ld_library_path:+${ld_library_path}:}${path}"
    fi
done
export LD_LIBRARY_PATH="${ld_library_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export AUDITWHEEL_LD_LIBRARY_PATH="${LD_LIBRARY_PATH}"

glibc_version="$(ldd --version 2>&1 | grep -oE '[0-9]+\.[0-9]+' | tail -n 1)"
if [[ -z "${glibc_version}" ]]; then
    echo "ERROR: unable to determine glibc version" >&2
    exit 1
fi
platform="manylinux_${glibc_version/./_}_x86_64"

shopt -s nullglob
wheels=("${IN_DIR}"/*.whl)
shopt -u nullglob
if [[ "${#wheels[@]}" -ne 1 ]]; then
    echo "ERROR: expected one wheel in ${IN_DIR}, found ${#wheels[@]}" >&2
    exit 1
fi

# These libraries are supplied by the matching HCU/DTK and PyTorch runtime.
# Bundling them would make the wheel large and could mix incompatible runtimes.
excluded_libraries=(
    'libgalaxyhip.so*'
    'libamdhip64.so*'
    'libhsa-runtime64.so*'
    'libhsakmt.so*'
    'libamd_comgr.so*'
    'libMIOpen.so*'
    'librccl.so*'
    'libhipblas.so*'
    'libhipblaslt.so*'
    'libhipfft.so*'
    'libhiprand.so*'
    'libhipsolver.so*'
    'libhipsparse.so*'
    'libhipnn.so*'
    'librocblas.so*'
    'librocsolver.so*'
    'librocfft.so*'
    'librocrand.so*'
    'librocsparse.so*'
    'librocm_smi64.so*'
    'librocfft-device-*.so*'
    'libc10.so*'
    'libc10_hip.so*'
    'libtorch.so*'
    'libtorch_cpu.so*'
    'libtorch_hip.so*'
    'libtorch_python.so*'
    'libomp.so*'
)

exclude_args=()
for library in "${excluded_libraries[@]}"; do
    exclude_args+=(--exclude "${library}")
done

mkdir -p "${OUT_DIR}"
rm -f "${OUT_DIR}"/*.whl
auditwheel repair \
    --plat "${platform}" \
    --strip \
    "${exclude_args[@]}" \
    --wheel-dir "${OUT_DIR}" \
    "${wheels[0]}"

shopt -s nullglob
repaired_wheels=("${OUT_DIR}"/*manylinux*.whl)
shopt -u nullglob
if [[ "${#repaired_wheels[@]}" -ne 1 ]]; then
    echo "ERROR: expected one repaired manylinux wheel, found ${#repaired_wheels[@]}" >&2
    exit 1
fi
echo "Created ${repaired_wheels[0]}"
