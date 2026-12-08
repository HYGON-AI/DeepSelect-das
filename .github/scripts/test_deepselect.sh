#!/usr/bin/env bash
set -euo pipefail

set +u
source /opt/dtk/env.sh
set -u

: "${WHEEL_PATH:?WHEEL_PATH must point to the wheel from the build job}"
repo_dir="$(pwd -P)"
python3 -m pip install --no-cache-dir -r "${TORCH_REQUIREMENT:?}" numpy pytest
python3 -m pip install --force-reinstall --no-deps "${WHEEL_PATH}"

# Keep the checkout off sys.path so imports resolve to the installed wheel.
test_dir="$(mktemp -d)"
trap 'rm -rf "${test_dir}"' EXIT
cd "${test_dir}"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
python3 - "${repo_dir}" <<'PY'
import pathlib
import sys

import torch

assert torch.version.hip, "HIP-enabled PyTorch is required"
assert torch.cuda.is_available(), "No HCU is available; refusing to skip the HCU suite"
assert torch.cuda.device_count() == 1, "This job requires exactly one visible HCU"
device = torch.cuda.get_device_properties(0)
arch = device.gcnArchName.split(":")[0]
assert arch in ("gfx936", "gfx938"), f"Unsupported HCU architecture: {arch}"

import deep_select
import deep_select.deep_select_hcu

assert not pathlib.Path(deep_select.__file__).resolve().is_relative_to(
    pathlib.Path(sys.argv[1]).resolve()
), "DeepSelect was imported from the source checkout"
print(f"torch={torch.__version__}, HIP={torch.version.hip}, device={device}")
print(f"DeepSelect={deep_select.__version__}, installed at {deep_select.__file__}")
PY
mkdir -p "${ARTIFACT_DIR:?}"
python3 -m pytest --import-mode=importlib -v -ra \
  --junitxml="${ARTIFACT_DIR:?}/pytest-hcu.xml" "${repo_dir}/tests/test_hcu.py"
