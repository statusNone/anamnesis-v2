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
canonical() {
    IFS= read -r -d '' REPLY < <(realpath -ze -- "$1") || die "invalid path: $1"
    [[ ! $REPLY =~ [[:cntrl:]] ]] || die "control character in path"
}
canonical "$0"
root=${REPLY%/*}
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
                --fovea-kv) canonical "$2"; kv=$REPLY ;;
            esac
            shift 2 ;;
        *) die "unknown option $1" ;;
    esac
done
case $download in ''|qwen3-0.6b|qwen3-4b) ;; *) die "unknown model $download" ;; esac
if [[ $(uname -s) != Linux || $backend == metal ]]; then
    die "unsupported platform/backend: fovea-kv v2.4.0 and anamnesis currently require Linux"
fi
cuda_available() { [[ ${CUDA_VISIBLE_DEVICES-unset} != "" && ${CUDA_VISIBLE_DEVICES-unset} != NoDevFiles && -e /dev/nvidiactl ]] && command -v nvcc >/dev/null; }
case $backend in
    auto) if cuda_available; then backend=cuda; else backend=cpu; fi ;;
    cuda) cuda_available || die "CUDA requires visible devices and nvcc" ;;
    cpu) export CUDA_VISIBLE_DEVICES="" ;;
    *) die "unknown backend $backend" ;;
esac
if [[ -z $kv && -d $root/../fovea-kv ]]; then canonical "$root/../fovea-kv"; kv=$REPLY; fi
echo "backend=$backend prefix=$prefix fovea-kv=${kv:-clone v2.4.0} download=${download:-none}"
if $dry; then exit 0; fi
[[ ! $prefix =~ [[:cntrl:]] ]] || die "control character in prefix"
mkdir -p -- "$prefix"
canonical "$prefix"
prefix=$REPLY
share=$prefix/share/anamnesis
install -d -- "$prefix/bin" "$prefix/lib" "$share"
# Serialize installers targeting the same prefix.
exec {lock_fd}<"$share"
flock -x "$lock_fd"
scratch=$(mktemp -d)
tmp_bin= tmp_lib= tmp_receipt= partial= clone_dir=
cleanup() {
    rm -rf -- "$scratch"
    if [[ -n $clone_dir ]]; then rm -rf -- "$clone_dir"; fi
    rm -f -- "$tmp_bin" "$tmp_lib" "$tmp_receipt" "$partial"
}
trap cleanup EXIT
if [[ -z $kv ]]; then
    kv=$share/fovea-kv
    if [[ ! -d $kv ]]; then
        clone_dir=$(mktemp -d -- "$share/.fovea-kv.XXXXXX")
        git clone --depth 1 --branch v2.4.0 https://github.com/statusNone/fovea-kv "$clone_dir"
        mv -T -- "$clone_dir" "$kv"
        clone_dir=
    fi
fi
canonical "$kv"
kv=$REPLY
ln -s -- "$kv" "$scratch/fovea-kv"
ANAMNESIS_BUILD_SHA=
if [[ -e $root/.git ]]; then
    ANAMNESIS_BUILD_SHA=$(git -C "$root" rev-parse --short=12 HEAD)
    dirty=$(git -C "$root" status --porcelain --untracked-files=normal)
    if [[ -n $dirty ]]; then ANAMNESIS_BUILD_SHA+=-dirty; fi
fi
export ANAMNESIS_BUILD_SHA
cuda_flag=OFF
if [[ $backend == cuda ]]; then cuda_flag=ON; fi
cmake -S "$kv" -B "$scratch/native" -DCMAKE_BUILD_TYPE=Release "-DFOVEA_KV_ENABLE_CUDA=$cuda_flag"
cmake --build "$scratch/native" --parallel 2 --target fovea_kv
mkdir "$scratch/app"
cp "$root/Cargo.toml" "$root/build.rs" "$scratch/app/"
ln -s -- "$root/src" "$scratch/app/src"
ln -s -- "$root/assets" "$scratch/app/assets"
export ANAMNESIS_BACKEND=$backend FOVEA_KV_LIB_DIR="$scratch/native" CARGO_TARGET_DIR="$scratch/target"
export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-rpath,\$ORIGIN/../lib"
cargo build --release --offline --manifest-path "$scratch/app/Cargo.toml" --bin anamnesis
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
        curl -fL --retry 2 "$url" -o "$partial"
        verify_model "${partial##*/}"
        mv -- "$partial" "$models/$name"
    fi
    echo "model=$models/$name"
fi
tmp_bin=$(mktemp -- "$prefix/bin/.anamnesis.XXXXXX")
tmp_lib=$(mktemp -- "$prefix/lib/.libfovea_kv.XXXXXX")
tmp_receipt=$(mktemp -- "$share/.install.toml.XXXXXX")
install -m 755 -- "$scratch/native/libfovea_kv.so" "$tmp_lib"
install -m 755 -- "$scratch/target/release/anamnesis" "$tmp_bin"
field() {
    local value=$2
    value=${value//\\/\\\\}
    value=${value//\"/\\\"}
    printf '%s = "%s"\n' "$1" "$value"
}
{
    echo '# Written by anamnesis install.sh'
    field repo_dir "$root"
    field fovea_kv_dir "$kv"
    field prefix "$prefix"
    field backend "$backend"
    field installed_sha "$ANAMNESIS_BUILD_SHA"
} > "$tmp_receipt"
chmod 644 -- "$tmp_receipt"
mv -fT -- "$tmp_lib" "$prefix/lib/libfovea_kv.so"
mv -fT -- "$tmp_bin" "$prefix/bin/anamnesis"
mv -fT -- "$tmp_receipt" "$share/install.toml"
if [[ -f $root/assets/jepa-v5-wpk256.f4.bin ]]; then
    install -d -m 700 -- "$share/models"
    (cd -- "$root/assets" && sha256sum -c MANIFEST.sha256 >/dev/null)
    tmp_jepa=$(mktemp -- "$share/models/.jepa-v5.XXXXXX")
    install -m 600 -- "$root/assets/jepa-v5-wpk256.f4.bin" "$tmp_jepa"
    mv -fT -- "$tmp_jepa" "$share/models/jepa-v5-wpk256.f4.bin"
fi
echo "installed $prefix/bin/anamnesis"
echo "Tip: run anamnesis setup to configure ~/.config/anamnesis/config.toml and list GGUFs with anamnesis models."
