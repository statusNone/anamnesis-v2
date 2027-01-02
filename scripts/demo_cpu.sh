#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings"
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
if [[ -e /dev/nvidiactl ]]; then
    command -v bwrap >/dev/null || { echo 'Install bubblewrap to isolate the CPU demo on this NVIDIA host.' >&2; exit 1; }
    exec bwrap --bind / / --dev /dev --proc /proc "$root/scripts/demo_cpu.sh" "$@"
fi
usage() { echo "Usage: ./scripts/demo_cpu.sh --model /path/to/Qwen3-0.6B-Q8_0.gguf (or use --download)" >&2; exit 2; }
interactive=()
if [[ ${1:-} == --interactive ]]; then interactive=(--interactive); shift; fi
model=${FOVEA_MODEL_PATH:-}
download=false
case $# in
    0) ;;
    1) [[ $1 == --download ]] || usage; download=true ;;
    2) [[ $1 == --model ]] || usage; model=$2 ;;
    *) usage ;;
esac
[[ $download == true || -f "$model" ]] || usage
started=$(python3 -c 'import time; print(time.monotonic())')
cache=${XDG_CACHE_HOME:-"$HOME/.cache"}/anamnesis
mkdir -p "$cache"
scratch=$(mktemp -d)
partial=
trap 'rm -rf -- "$scratch"; if [[ -n "$partial" ]]; then rm -f -- "$partial"; fi' EXIT
if [[ $download == true ]]; then
    model=$cache/Qwen3-0.6B-Q8_0.gguf
    expected=9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031
    if [[ ! -f $model ]]; then
        partial=$(mktemp "$cache/model.XXXXXX")
        curl -fL --retry 2 -o "$partial" 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf'
        echo "$expected  $partial" | sha256sum --check --status
        mv -- "$partial" "$model"
        partial=
    fi
fi
model=$(realpath -- "$model")
digest=$(sha256sum <"$model")
digest=${digest%% *}
if [[ $download == true && $digest != "$expected" ]]; then
    echo "Unexpected cached model digest. Remove $model and retry --download." >&2
    exit 1
fi
kv=$(cd -- "${FOVEA_KV_DIR:-"$root/../fovea-kv"}" && pwd)
build=$kv/build
if [[ ! -f $build/libfovea_kv.so || ! -x $build/fovea-calibrate ]]; then
    cmake -S "$kv" -B "$build" -DCMAKE_BUILD_TYPE=Release -DFOVEA_KV_ENABLE_CUDA=OFF
    cmake --build "$build" --parallel 2 --target fovea_kv fovea-calibrate
fi
export FOVEA_KV_LIB_DIR=$build LD_LIBRARY_PATH="$build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
profile=$cache/$digest.fovea.json
echo "1. CPU calibration (ngl=0)"
if [[ ! -f $profile ]]; then
    "$build/fovea-calibrate" "$model" --ngl 0 --threads 6 --out "$profile"
fi
python3 - "$profile" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    p = json.load(stream)
if not p['compatible'] or p['sharp_logit_error'] != 0 or p['open_nvidia_fds'] != 0:
    sys.exit("Calibration failed CPU or SHARP parity checks")
print(f"Gaze L{p['peak_gaze_layer']}  W_sig L{p['peak_wsig_layer']}  BOKEH +{p['bokeh_delta']}  SHARP parity error {p['sharp_logit_error']:.6f}")
PY
# Give Cargo its sibling path layout and keep its generated lockfile temporary.
mkdir "$scratch/app"
cp "$root/Cargo.toml" "$scratch/app/"
ln -s "$kv" "$scratch/fovea-kv"
ln -s "$root"/{src,build.rs,examples} "$scratch/app/"
manifest=$scratch/app/Cargo.toml
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$root/target"}
mkdir "$scratch/workspace"
cargo run --release --offline --manifest-path "$manifest" --example turnkey_demo -- "$model" "$profile" "$scratch/workspace" "${interactive[@]}"
python3 -c 'import sys,time; print(f"  Total wall time         {time.monotonic()-float(sys.argv[1]):.3f} s")' "$started"
