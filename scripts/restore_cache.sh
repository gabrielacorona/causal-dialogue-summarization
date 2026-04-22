#!/usr/bin/env bash
# Extract the tarballed API cache back into pipeline_v2/.api_cache/
# Run this once after cloning the repo.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARBALL="$REPO_ROOT/pipeline_v2/cache.tar.zst"
CACHE_DIR="$REPO_ROOT/pipeline_v2/.api_cache"

if [ ! -f "$TARBALL" ]; then
    echo "ERROR: $TARBALL not found. Did LFS fetch the tarball?"
    echo "Run: git lfs pull"
    exit 1
fi

if [ -d "$CACHE_DIR" ] && [ "$(ls -A "$CACHE_DIR" 2>/dev/null)" ]; then
    echo "Cache dir $CACHE_DIR already populated. Skipping."
    echo "To force re-extract: rm -rf $CACHE_DIR && $0"
    exit 0
fi

echo "Extracting cache..."
tar --use-compress-program="zstd -d" -xf "$TARBALL" -C "$REPO_ROOT/pipeline_v2"
echo "Done: $(ls "$CACHE_DIR" | wc -l | tr -d ' ') files in $CACHE_DIR"
