#!/bin/sh
# Fetch the pinned dependencies for the EwokOS txiki.js build.
#
# The dependencies are deliberately not vendored: QuickJS-ng and libuv are
# large upstream trees.  This script pins the exact revisions txiki.js uses
# and applies the EwokOS patches to libuv and txiki.js.

set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
DEPS_DIR=${DEPS_DIR:-"$ROOT/third_party"}

QUICKJS_URL=https://github.com/quickjs-ng/quickjs.git
QUICKJS_REV=7b5f588e0f9b643e2996f291bfc861abeaceddc2

LIBUV_URL=https://github.com/libuv/libuv.git
LIBUV_REV=dd9f081cc55a4d83e2a976848d074f28ee5f34eb

# Upstream txiki.js core and its bundled Ada URL parser.
TXIKI_URL=https://github.com/saghul/txiki.js.git
TXIKI_REV=4cf1eccef7dc739f1cc8b43347098b1374e426de

fetch_repo() {
    dir=$1
    url=$2
    rev=$3

    if [ -e "$dir" ] || [ -L "$dir" ]; then
        if [ -e "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" = "$rev" ]; then
            echo "== $dir already at $rev"
            return
        fi
        echo "Refusing to replace $dir. Move it aside or set DEPS_DIR." >&2
        exit 1
    fi
    echo "== fetching $dir @ $rev"
    mkdir "$dir"
    git -C "$dir" init -q
    git -C "$dir" remote add origin "$url"
    git -C "$dir" fetch -q --depth 1 origin "$rev"
    git -C "$dir" checkout -q FETCH_HEAD
}

mkdir -p "$DEPS_DIR"
fetch_repo "$DEPS_DIR/quickjs-ng" "$QUICKJS_URL" "$QUICKJS_REV"
fetch_repo "$DEPS_DIR/libuv" "$LIBUV_URL" "$LIBUV_REV"
fetch_repo "$DEPS_DIR/txiki.js" "$TXIKI_URL" "$TXIKI_REV"

apply_patch() {
    dir=$1
    patch=$2
    if git -C "$dir" apply --reverse --check "$patch" 2>/dev/null; then
        return
    fi
    echo "== applying $patch"
    git -C "$dir" apply "$patch"
}

apply_patch "$DEPS_DIR/libuv" "$ROOT/patches/libuv-ewokos.patch"
apply_patch "$DEPS_DIR/txiki.js" "$ROOT/patches/txiki-ewokos.patch"
echo "== dependencies ready in $DEPS_DIR"
