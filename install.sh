#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
usage() {
    cat <<'HELP'
Usage: ./install.sh [--prefix DIR] [--backend auto|cpu|cuda|metal]
                    [--fovea-kv DIR] [--download-model [qwen3-0.6b|qwen3-4b]] [--dry-run]
Requires Rust, CMake, llama.cpp (including ggml development files),
OpenSSL, SQLite, pkg-config and jansson. Model downloads are opt-in.
HELP
}
die() { echo "install: $*" >&2; exit 1; }
root=$(cd -- "$(dirname -- "$0")" && pwd)
prefix=$HOME/.local
backend=auto
kv=
download=
dry=false
while (($#)); do
    case $1 in
        --help|-h) usage; exit 0 ;;
        --dry-run) dry=true; shift ;;
        --download-model)
            download=qwen3-0.6b; shift
            if (($#)) && [[ $1 != --* ]]; then download=$1; shift; fi ;;
        --prefix|--backend|--fovea-kv)
            (($# >= 2)) && [[ -n $2 && $2 != --* ]] || die "missing value for $1"
            case $1 in
                --prefix) prefix=$2 ;;
                --backend) backend=$2 ;;
                --fovea-kv) kv=$(cd -- "$2" && pwd) ;;
            esac
            shift 2 ;;
        *) die "unknown option $1" ;;
    esac
done
case $download in ''|qwen3-0.6b|qwen3-4b) ;; *) die "unknown model $download" ;; esac
if [[ $(uname -s) != Linux || $backend == metal ]]; then
    die "unsupported platform/backend: fovea-kv v2.3.2 and anamnesis-v2 currently require Linux"
fi
cuda_available() { [[ ${CUDA_VISIBLE_DEVICES-unset} != "" && ${CUDA_VISIBLE_DEVICES-unset} != NoDevFiles && -e /dev/nvidiactl ]] && command -v nvcc >/dev/null; }
case $backend in
    auto) if cuda_available; then backend=cuda; else backend=cpu; fi ;;
    cuda) cuda_available || die "CUDA requires visible devices and nvcc" ;;
    cpu) export CUDA_VISIBLE_DEVICES="" ;;
    *) die "unknown backend $backend" ;;
esac
if [[ -z $kv && -d $root/../fovea-kv ]]; then kv=$(cd -- "$root/../fovea-kv" && pwd); fi
echo "backend=$backend prefix=$prefix fovea-kv=${kv:-clone v2.3.2} download=${download:-none}"
if $dry; then exit 0; fi
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
if [[ -z $kv ]]; then
    kv=$scratch/fovea-kv
    git clone --depth 1 --branch v2.3.2 https://github.com/statusNone/fovea-kv "$kv"
else
    ln -s -- "$kv" "$scratch/fovea-kv"
fi
cmake -S "$kv" -B "$scratch/native" -DCMAKE_BUILD_TYPE=Release
cmake --build "$scratch/native" --parallel 2 --target fovea_kv
mkdir "$scratch/app"
cp "$root/Cargo.toml" "$root/build.rs" "$scratch/app/"
ln -s -- "$root/src" "$scratch/app/src"
export ANAMNESIS_BACKEND=$backend FOVEA_KV_LIB_DIR="$scratch/native" CARGO_TARGET_DIR="$scratch/target"
export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-rpath,\$ORIGIN/../lib"
cargo build --release --offline --manifest-path "$scratch/app/Cargo.toml" --bin anamnesis
install -d -- "$prefix/bin" "$prefix/lib"
install -m 755 -- "$scratch/native/libfovea_kv.so" "$prefix/lib/libfovea_kv.so"
install -m 755 -- "$scratch/target/release/anamnesis" "$prefix/bin/anamnesis"
if [[ -n $download ]]; then
    case $download in
        qwen3-0.6b)
            name=Qwen3-0.6B-Q8_0.gguf
            digest=9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031
            url=https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/$name ;;
        qwen3-4b)
            name=Qwen3-4B-Q4_K_M.gguf
            digest=f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a
            url=https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/$name ;;
    esac
    models="${XDG_CACHE_HOME:-$HOME/.cache}/anamnesis/models"
    mkdir -p -- "$models"
    verify_model() {
        (cd -- "$models" && printf '%s  %s\n' "$digest" "$1" | sha256sum -c -)
    }
    if [[ -f $models/$name ]]; then
        verify_model "$name"
    else
        partial=$(mktemp -- "$models/.download.XXXXXX")
        trap 'rm -rf -- "$scratch"; rm -f -- "$partial"' EXIT
        curl -fL --retry 2 "$url" -o "$partial"
        verify_model "${partial##*/}"
        mv -- "$partial" "$models/$name"
    fi
    echo "model=$models/$name"
fi
echo "installed $prefix/bin/anamnesis"
echo "Tip: configure ~/.config/anamnesis/config.toml and list GGUFs with anamnesis models."
