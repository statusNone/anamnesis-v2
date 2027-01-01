#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
root=$(pwd -P)
kv=$(realpath ../fovea-kv)
t=$(mktemp -d)
trap 'rm -rf -- "$t"' EXIT
export XDG_DATA_HOME="$t/data" XDG_CONFIG_HOME="$t/config" TMPDIR="$t"
export GIT_AUTHOR_NAME=Test GIT_COMMITTER_NAME=Test GIT_AUTHOR_EMAIL=test@localhost GIT_COMMITTER_EMAIL=test@localhost
git clone -q --no-local "$root" "$t/seed"
git ls-files --cached --others --exclude-standard -z | tar --null -T - -cf - | tar -C "$t/seed" -xf -
git -C "$t/seed" add -A
git -C "$t/seed" commit --allow-empty -qm 'Fixture A'
git clone -q --bare "$t/seed" "$t/origin"
git clone -q "$t/origin" "$t/work"
a=$(git -C "$t/work" rev-parse --short=12 HEAD)
git -C "$t/seed" commit --allow-empty -qm 'Fixture B'
git -C "$t/seed" push -q "$t/origin" HEAD
b=$(git -C "$t/seed" rev-parse --short=12 HEAD)
prefix="$t/"'prefix with "quotes" and \slash'
toml_prefix="$t/"'prefix with \"quotes\" and \\slash'

bin="$prefix/bin/anamnesis"
receipt="$prefix/share/anamnesis/install.toml"
"$t/work/install.sh" --prefix "$prefix" --backend cpu --fovea-kv "$kv"
export LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
verify() {
    local sha=$1 version expected_version
    expected_version=$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$root/Cargo.toml" | head -n 1)
    [[ -n $expected_version ]]
    version=$("$bin" --version)
    echo "$version"
    [[ $version == "anamnesis $expected_version ($sha)" ]]
    echo "receipt mode=$(stat -c %a "$receipt")"
    [[ $(stat -c %a "$receipt") == 644 ]]
    cat "$receipt"
    diff - "$receipt" <<EOF
# Written by anamnesis install.sh
repo_dir = "$t/work"
fovea_kv_dir = "$kv"
prefix = "$toml_prefix"
backend = "cpu"
installed_sha = "$sha"
EOF
}
verify "$a"
run() {
    echo "+ anamnesis update $*"
    output=$("$bin" update "$@" 2>&1) && rc=0 || rc=$?
    printf '%s\nrc=%d\n' "$output" "$rc"
}
inode=$(stat -c %i "$bin")
lib=$(stat -c %i "$prefix/lib/libfovea_kv.so")
run --check
[[ $rc == 0 && $output == *'up to date'* ]]
run
[[ $rc == 0 && $output == "anamnesis is already up to date ($a)" && $(stat -c %i "$bin") == "$inode" ]]
run --backend auto
[[ $rc == 0 && $output == "anamnesis is already up to date ($a)" ]]
run --check --pull
[[ $rc == 0 && $output == *"upstream: $b"* && $output == *'update available'* && $(git -C "$t/work" rev-parse --short=12 HEAD) == "$a" ]]
git -C "$t/work" config status.showUntrackedFiles no
touch "$t/work/dirty"
run --pull
[[ $rc == 1 && $output == *'commit or stash before --pull'* ]]
[[ $(git -C "$t/work" rev-parse --short=12 HEAD) == "$a" ]]
unlink "$t/work/dirty"
run --pull
[[ $rc == 0 && $output == *"updated anamnesis: $a -> $b"* && $(stat -c %i "$bin") != "$inode" && $(stat -c %i "$prefix/lib/libfovea_kv.so") != "$lib" ]]
verify "$b"
# Probe the dispatch boundary on a clean, current checkout.
mkdir "$t/stub"
cat > "$t/stub/bash" <<'STUB'
#!/bin/sh
printf 'argv=[%s]\n' "$@"
exit 21
STUB
chmod 755 "$t/stub/bash"
run_stub() {
    PATH="$t/stub:$PATH" run "$@"
    [[ $rc == 1 && $output == "argv=[--]"$'\n'"argv=[$t/work/install.sh]"* && $output == *"argv=[$prefix]"* &&
       $output == *"argv=[$kv]"* && $output == *'install.sh failed'* ]]
}
run_stub --force
[[ $output == *'argv=[cpu]'* ]]
run_stub --backend cuda
[[ $output == *'argv=[cuda]'* ]]

# Keep the installed SHA equal to local HEAD while varying the tracking branch.
git -C "$t/seed" switch -q --detach "$a"
git -C "$t/seed" push -q "$t/origin" HEAD:refs/heads/behind
git -C "$t/seed" commit --allow-empty -qm 'Different child of A'
git -C "$t/seed" push -q "$t/origin" HEAD:refs/heads/diverged
git -C "$t/work" fetch -q
git -C "$t/work" branch --set-upstream-to=origin/behind
run --check --pull
[[ $rc == 0 && $output == *"upstream: $a"* && $output == *'up to date' ]]
run --pull
[[ $rc == 0 && $output == "anamnesis is already up to date ($b)" ]]
git -C "$t/work" branch --set-upstream-to=origin/diverged
run --check --pull
[[ $rc == 1 && $output == *'fast-forward'* ]]
[[ $(git -C "$t/work" rev-parse --short=12 HEAD) == "$b" ]]

# A tarball unpacked inside a checkout cannot use the enclosing repository.
mkdir "$t/work/sub"
cp "$t/work/install.sh" "$t/work/sub/"
sed -i 's|/work"$|/work/sub"|' "$receipt"
run --check
[[ $rc == 1 && $output == *'missing .git'* ]]
run --pull
[[ $rc == 1 && $output == *'missing .git'* ]]
sed -i 's|/work/sub"$|/work"|' "$receipt"
GIT_WORK_TREE="$t/work/sub" run --check
[[ $rc == 1 && $output == *'does not match the Git checkout root'* ]]
