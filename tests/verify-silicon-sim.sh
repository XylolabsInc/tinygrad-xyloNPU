#!/usr/bin/env bash
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Run ../verify-silicon.sh --sim-only, or skip when the host tools are missing.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
bash -n "$root/verify-silicon.sh"
missing=()
for tool in uv clang mxcc aries-rt dxcc dxcc-sim dx_open_rt; do
  command -v "$tool" >/dev/null || missing+=("$tool")
done
if ! command -v xylo-dx-chain >/dev/null && [[ -z ${DX_RUNTIME_ROOT:-} ]]; then
  missing+=("DX_RUNTIME_ROOT")
fi
if (( ${#missing[@]} )); then
  echo "SKIP: verify-silicon.sh --sim-only is missing ${missing[*]}"
  exit 0
fi
"$root/verify-silicon.sh" --sim-only
echo "PASS: verify-silicon.sh --sim-only"
