#!/bin/bash
# The C library and its weights travel together, including in editable installs.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/downloads src/hands/bin
stage=$(mktemp -d "$PWD/build/audio.XXXXXX")
trap 'rm -rf "$stage"' EXIT

while read -r digest name url; do
    file="build/downloads/${url##*/}"
    if [[ ! -f "$file" ]] || ! printf '%s  %s\n' "$digest" "$file" | shasum -a 256 --check --quiet; then
        curl -fsSL --retry 2 --output "$stage/$name" "$url"
        printf '%s  %s\n' "$digest" "$stage/$name" | shasum -a 256 --check
        mv "$stage/$name" "$file"
    fi
    cp "$file" "$stage/$name"
done < scripts/audio-sources.txt

# LocalVQE patches its ggml submodule in place. Each pinned pair gets a separate, incremental CMake build.
key=$(awk '/\.tar\.gz / {printf "-%s", substr($1,1,8)}' scripts/audio-sources.txt)
build="$PWD/build/audio$key"
if [[ ! -d "$build/source" ]]; then
    mkdir -p "$stage/source/ggml/vendor/ggml" "$build"
    tar -xzf "$stage/localvqe.tar.gz" --strip-components 1 -C "$stage/source"
    tar -xzf "$stage/ggml.tar.gz" --strip-components 1 -C "$stage/source/ggml/vendor/ggml"
    mv "$stage/source" "$build/"
fi
# git apply must treat the extracted ggml tree as its root, even inside a Hands checkout.
export GIT_CEILING_DIRECTORIES="$build" MACOSX_DEPLOYMENT_TARGET=12.0
cmake -S "$build/source/ggml" -B "$build/out" -DCMAKE_BUILD_TYPE=Release \
    -DLOCALVQE_BUILD_SHARED=ON -DGGML_NATIVE=OFF -DGGML_METAL=OFF -DGGML_OPENMP=OFF
cmake --build "$build/out" -j2 --target localvqe_shared

{
    echo "LocalVQE and weights (Apache 2.0), ggml with LocalVQE GRU patch (MIT)"
    cat scripts/audio-sources.txt "$build/source/LICENSE" "$build/source/ggml/vendor/ggml/LICENSE"
} > "$stage/LICENSE-audio.txt"
# Replace the images without truncating files mapped by an active developer session.
cp "$build/out/liblocalvqe.dylib" "$stage/"
mv "$stage/"{liblocalvqe.dylib,localvqe.gguf,adaptive.gguf,LICENSE-audio.txt} src/hands/bin/
