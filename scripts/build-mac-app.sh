#!/bin/bash
# Build on Apple silicon with the wheel toolchain. Only the contents of Hands.app travel to the user.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo 'Build Hands.app on an Apple silicon Mac.' >&2; exit 1; }

# [LAW:one-source-of-truth] select compatible MLX wheels even on a newer builder.
# The arm64 load commands of the result determine the actual minimum.
export MACOSX_DEPLOYMENT_TARGET=15.2
export GOMAXPROCS=3
mkdir -p build/downloads dist
stage=$(mktemp -d "$PWD/build/mac.XXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/Hands.app"
resources="$app/Contents/Resources"
notices="$resources/Notices"
mkdir -p "$notices" "$app/Contents/MacOS"

# A companion assembled from the exact downloads used by this build.
sources="$stage/sources"
mkdir -p "$sources"/{build/downloads,scripts,fritter}
cp scripts/{build-mac-app.sh,macapp.py,build-audio.sh,audio-sources.txt} "$sources/scripts/"
cp fritter/go.{mod,sum} "$sources/fritter/"
cp uv.lock "$sources/"
{ clang --version; xcrun --show-sdk-version; go version; cmake --version; uv --version; git rev-parse HEAD; } > "$sources/toolchain.txt"

download() {
    local url="$1" digest="$2" file="build/downloads/$3"
    shift 3
    if [[ ! -f "$file" ]]; then
        curl -fsSL --retry 2 "$@" --output "$stage/download" "$url"
        mv "$stage/download" "$file"
    fi
    printf '%s  %s\n' "$digest" "$file" | shasum -a 256 --check
    printf '%s  %s\n' "$digest" "$url" >> "$notices/sources.txt"
    cp "$file" "$sources/$file"
}

# [LAW:one-source-of-truth] Record the same source and weight pins the wheel hook consumes.
while read -r digest _ url; do
    download "$url" "$digest" "${url##*/}"
done < scripts/audio-sources.txt

source_archive() {
    download "$1" "$2" "${1##*/}"
    tar -xf "build/downloads/${1##*/}" -C "$stage"
}

source_archive https://github.com/astral-sh/python-build-standalone/releases/download/20260623/cpython-3.12.13%2B20260623-aarch64-apple-darwin-pgo%2Blto-full.tar.zst \
    ce5a2d552077d869f69dc25d834c2fe4d036f9d78e770fb5d916273db802cabc
source_archive https://github.com/libevent/libevent/releases/download/release-2.1.12-stable/libevent-2.1.12-stable.tar.gz \
    92e6de1be9ec176428fd2367677e61ceffc2ee1cb119035037a27d346b0403bb
source_archive https://github.com/tmux/tmux/releases/download/3.8a/tmux-3.8a.tar.gz \
    fabf29af2d69e2760f3d07aed912f281907290a25ec4459e31e4b8cff154d0c9
source_archive https://files.portaudio.com/archives/pa_stable_v190700_20210406.tgz \
    47efbf42c77c19a05d22e627d42873e991ec0c1357219c0d74ce6a2948cb2def

source_archive https://ffmpeg.org/releases/ffmpeg-8.1.1.tar.xz \
    b6863adde98898f42602017462871b5f6333e65aec803fdd7a6308639c52edf3
source_archive https://downloads.xiph.org/releases/opus/opus-1.5.2.tar.gz \
    65c1d2f78b9f2fb20082c38cbe47c951ad5839345876e46941612ee87f9a7ce1

source_archive https://github.com/libsndfile/libsndfile/releases/download/1.2.2/libsndfile-1.2.2.tar.xz \
    3799ca9924d3125038880367bf1468e53a1b7e3686a934f098b7e1d286cdb80e

# Pin an Apple silicon Sequoia bottle rather than requiring a host GCC or its deployment floor.
# QQ== is Homebrew's public anonymous pull header for GHCR.
download "https://ghcr.io/v2/homebrew/core/gcc/blobs/sha256:8c57a4e5c65c93b90b280e3e761833f946b5a7d186f2067d239af44b71c5a577" \
    8c57a4e5c65c93b90b280e3e761833f946b5a7d186f2067d239af44b71c5a577 "gcc-16.2.0-arm64_sequoia.tar.gz" -H 'Authorization: Bearer QQ=='
tar -xf "build/downloads/gcc-16.2.0-arm64_sequoia.tar.gz" -C "$stage" gcc/16.2.0/.brew/gcc.rb gcc/16.2.0/lib/gcc/current
cp "$stage/gcc/16.2.0/.brew/gcc.rb" "$sources/"
download "https://ftp.gnu.org/gnu/gcc/gcc-16.2.0/gcc-16.2.0.tar.xz" \
    e6738e29597f733270731aa90600f37ffdc045079dfc27ec7e8192cc81085c3e "gcc-16.2.0.tar.xz"
download "https://raw.githubusercontent.com/Homebrew/homebrew-core/72107a4224fac9a7310e3d9b54f0265a23976529/Patches/gcc/gcc-16.2.0.diff" \
    578a78ae0bc62a02f260b6a20c7f23e71deee16ed644e9cb5619247be4df5a71 "gcc-16.2.0.diff"

runtime="$resources/runtime"
mkdir -p "$runtime/bin" "$runtime/lib"
# The full distribution identifies the libraries statically linked into libpython.
mkdir "$notices/python"
mv "$stage/python/PYTHON.json" "$stage/python/licenses" "$notices/python/"
python="$stage/python/install"
cp "$python/bin/python3.12" "$runtime/bin/"
cp "$python/lib/libpython3.12.dylib" "$runtime/lib/"
mv "$python/lib/python3.12" "$runtime/lib/"
mv "$python/include" "$runtime/"
stdlib="$runtime/lib/python3.12"
rm -rf "$stdlib/site-packages" "$stdlib/lib-dynload/"_tkinter.* "$stdlib/idlelib" "$stdlib/tkinter"
cp "$stdlib/LICENSE.txt" "$notices/python.txt"
cp "$stage/libevent-2.1.12-stable/LICENSE" "$notices/libevent.txt"
cp "$stage/tmux-3.8a/COPYING" "$notices/tmux.txt"
cp "$stage/portaudio/LICENSE.txt" "$notices/portaudio.txt"
cp "$stage/libsndfile-1.2.2/COPYING" "$notices/libsndfile.txt"
# Hands consumes WAV. Keep the format library independent of optional system codecs.
(
    export PATH=/usr/bin:/bin:/usr/sbin:/sbin
    cd "$stage/portaudio"
    CFLAGS="-O2 -Wno-error=implicit-const-int-float-conversion" ./configure --quiet --disable-static --disable-mac-universal
    make -s -j 3 lib/libportaudio.la
    cd "$stage/libsndfile-1.2.2"
    ./configure --quiet --disable-static --disable-external-libs --disable-mpeg --disable-sqlite --disable-full-suite
    make -s -j 3 src/libsndfile.la
)

# Configure against the system curses and our static libevent, independent of Homebrew's tmux.
(
    export PATH=/usr/bin:/bin:/usr/sbin:/sbin
    cd "$stage/libevent-2.1.12-stable"
    ./configure --quiet --disable-shared --disable-openssl --disable-samples --disable-libevent-regress
    make -s -j 3
    export LIBEVENT_CFLAGS="-I$PWD/include" LIBEVENT_LIBS="$PWD/.libs/libevent.a"
    cd "$stage/tmux-3.8a"
    ./configure --quiet --disable-utf8proc --disable-jemalloc
    make -s -j 3
    cp tmux "$runtime/bin/tmux-server"
    # Explicit -S still addresses a particular terminal. A server Hands creates gets no user's config.
    cat > "$runtime/bin/tmux" <<'SH'
#!/bin/sh
exec "$(/usr/bin/dirname "$0")/tmux-server" -L com.promptctl.hands -f /dev/null "$@"
SH
    chmod 755 "$runtime/bin/tmux"
)
# PyAV's wheel includes optional video encoders with their own distribution terms.
# Build its exact FFmpeg ABI from source with the audio codecs Hands and WebRTC need.
(
    cd "$stage/opus-1.5.2"
    ./configure --quiet --prefix="$stage/audio" --disable-shared --disable-doc --disable-extra-programs --with-pic
    make -s -j 3 install
    cp COPYING "$notices/opus.txt"
    cd "$stage/ffmpeg-8.1.1"
    export PKG_CONFIG_PATH="" PKG_CONFIG_LIBDIR="$stage/audio/lib/pkgconfig"
    [[ "$(pkg-config --variable=prefix opus)" == "$stage/audio" ]] || {
        echo 'FFmpeg needs the Opus library built from the pinned source.' >&2
        exit 1
    }
    ./configure --prefix="$stage/media" --disable-autodetect --disable-static --enable-shared \
        --install-name-dir=@loader_path --disable-programs --disable-doc --disable-debug \
        --disable-everything --enable-libopus --enable-protocol=file,pipe \
        --enable-decoder='pcm_*,libopus,opus,flac,mp3*,aac,alac,vorbis' --enable-encoder='pcm_*,libopus,flac,aac' \
        --enable-demuxer='pcm_*,wav,aiff,flac,ogg,mp3,aac,mov,matroska' --enable-muxer='pcm_*,wav,aiff,flac,ogg,opus' \
        --enable-parser='opus,flac,mpegaudio,aac' --enable-filter='abuffer,abuffersink,aformat,aresample,atempo'
    make -s -j 3 install
    cp COPYING.LGPLv2.1 "$notices/ffmpeg.txt"
    grep "^FFMPEG_CONFIGURATION=" ffbuild/config.mak | sed "s|$stage|<build>|g" >> "$notices/sources.txt"
)
# [LAW:effects-at-boundaries] install into a disposable, noneditable environment. Its absolute
# script shebangs and interpreter symlinks have no place in the relocated application.
export UV_PROJECT_ENVIRONMENT="$stage/dependencies"
# uv's noneditable cache can outlive a source edit with unchanged pyproject metadata.
if [[ $# == 1 ]]; then
    mkdir "$stage/wheel"
    cp "$1" "$stage/wheel/"
elif [[ $# == 0 ]]; then
    uv build --wheel --out-dir "$stage/wheel"
else
    echo "usage: $0 [tested-mac-wheel]" >&2
    exit 2
fi
shasum -a 256 "$stage"/wheel/*.whl | awk '{ print $1 }' > "$notices/wheel.sha256"
uv sync --quiet --locked --no-dev --no-install-project --no-install-package av --no-install-package pyaudio \
    --link-mode copy --python "$runtime/bin/python3.12" --python-platform aarch64-apple-darwin
# Build both bindings against the libraries that travel with them, including on a clean release Mac.
# A cached extension can refer to a different codec build with the same version.
"$runtime/bin/python3.12" -IB - <<'PY' > "$stage/bindings.txt"
import tomllib
with open("uv.lock", "rb") as lock:
    packages = tomllib.load(lock)["package"]
for name in ("av", "pyaudio"):
    [source] = [p["sdist"] for p in packages if p["name"] == name]
    print(f'{name} @ {source["url"]} --hash={source["hash"]}')
PY
while read -r _ _ url hash; do
    download "$url" "${hash##*:}" "${url##*/}"
done < "$stage/bindings.txt"
PKG_CONFIG_LIBDIR="$stage/media/lib/pkgconfig" PKG_CONFIG_PATH="" \
    CPPFLAGS="-I\"$stage/portaudio/include\"" LDFLAGS="-L\"$stage/portaudio/lib/.libs\"" \
    uv pip install --no-cache --no-deps --require-hashes --python "$UV_PROJECT_ENVIRONMENT/bin/python" -r "$stage/bindings.txt"
uv pip install --quiet --no-deps --link-mode copy --python "$UV_PROJECT_ENVIRONMENT/bin/python" "$stage"/wheel/*.whl
mv "$runtime/include" "$python/"
mv "$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages" "$stdlib/"
site="$stdlib/site-packages"
cp "$site/hands/bin/LICENSE-audio.txt" "$notices/audio.txt"
# DWARF companions contain debug records, even when the file inside ends in .so.
find "$site" -type d -name '*.dSYM' -prune -exec rm -rf {} +
rm "$site"/hands-*.dist-info/direct_url.json "$site"/_sounddevice_data/portaudio-binaries/*.dll
mkdir "$site/av/.dylibs"
cp -P "$stage"/media/lib/*.dylib "$site/av/.dylibs/"
cp -fL "$stage/portaudio/lib/.libs/libportaudio.dylib" "$site/_sounddevice_data/portaudio-binaries/libportaudio.dylib"
cp -fL "$stage/libsndfile-1.2.2/src/.libs/libsndfile.dylib" "$site/_soundfile_data/libsndfile_arm64.dylib"
for lib in libgfortran.5.dylib libquadmath.0.dylib libgcc_s.1.1.dylib; do
    cp -f "$stage/gcc/16.2.0/lib/gcc/current/$lib" "$site/scipy/.dylibs/$lib"
    chmod u+w "$site/scipy/.dylibs/$lib"
    install_name_tool -id "@loader_path/$lib" "$site/scipy/.dylibs/$lib"
done
install_name_tool -change @rpath/libquadmath.0.dylib @loader_path/libquadmath.0.dylib \
    -change @rpath/libgcc_s.1.1.dylib @loader_path/libgcc_s.1.1.dylib "$site/scipy/.dylibs/libgfortran.5.dylib"
for lib in "$site"/scipy/.dylibs/*.dylib; do codesign --force --sign - "$lib"; done
(
    cd fritter
    go version >> "$notices/sources.txt"
    goroot=$(go env GOROOT)
    if [[ -f "$goroot/LICENSE" ]]; then
        cp "$goroot/LICENSE" "$notices/go.txt"
    else
        cp "$goroot/../LICENSE" "$notices/go.txt"
    fi
    go mod download all
    go list -m -f '{{if not .Main}}{{.Path}} {{.Version}} {{.Sum}}{{end}}' all >> "$notices/sources.txt"
    go list -m -f '{{if not .Main}}{{.Dir}}{{end}}' all | while read -r module; do
        license="$module/LICENSE"
        if [[ -f "$module/LICENSE.txt" ]]; then license="$module/LICENSE.txt"; fi
        cp "$license" "$notices/$(basename "$module").txt"
    done
)
clang -arch arm64 -fobjc-arc -Wl,-export_dynamic -framework AppKit -framework AVFoundation -framework CoreServices -o "$app/Contents/MacOS/Hands" mac-app/launcher.m mac-app/setup.m
(cd "$sources" && shasum -a 256 uv.lock fritter/go.{mod,sum} scripts/* gcc.rb toolchain.txt) >> "$notices/sources.txt"
"$runtime/bin/python3.12" -IB scripts/macapp.py "$app"
# Installer owns the payload as root. Let ordinary users read the bundled terms.
chmod -R a+rX "$notices"
codesign --force --sign - --entitlements mac-app/Hands.entitlements "$app"
codesign --verify --strict "$app"
mkdir "$stage/test-home"
env -i HOME="$stage/test-home" PATH=/usr/bin:/bin "$app/Contents/MacOS/Hands" --version
if [[ -e dist/Hands.app ]]; then mv dist/Hands.app "$stage/previous.app"; fi
cp -R "$notices" "$sources/Notices"
COPYFILE_DISABLE=1 tar -cf "$stage/Hands-sources.tar" -C "$stage" sources
mv "$stage/Hands-sources.tar" dist/
mv "$app" dist/Hands.app
echo "Built $PWD/dist/Hands.app"
