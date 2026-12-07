#!/usr/bin/env bash
set -euo pipefail

set +u
source /opt/dtk/env.sh
set -u

export DEEP_SELECT_BUILD_TARGET_PLATFORM=HCU
# Build both supported devices even on a runner without an HCU.
export PYTORCH_ROCM_ARCH="gfx936;gfx938"
hipcc --version
python3 setup.py bdist_wheel

shopt -s nullglob
wheels=(dist/*.whl)
[[ ${#wheels[@]} -eq 1 ]] || {
  echo "Expected exactly one DeepSelect wheel, found ${#wheels[@]}" >&2
  exit 1
}
python3 - "${wheels[0]}" <<'PY'
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as wheel:
    assert any(name.startswith("deep_select/deep_select_hcu") and name.endswith(".so")
               for name in wheel.namelist()), "The wheel does not contain the HCU extension"
print(f"Built HCU wheel: {sys.argv[1]}")
PY
