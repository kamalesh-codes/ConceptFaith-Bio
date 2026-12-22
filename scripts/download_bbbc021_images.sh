#!/usr/bin/env bash
# Download the 55 BBBC021 plate ZIP archives (~41-47 GB total).
# Usage: bash scripts/download_bbbc021_images.sh [DEST_DIR] [URL_LIST]
# Default DEST_DIR: $HOME/bbbc021/zips
set -euo pipefail

DEST="${1:-$HOME/bbbc021/zips}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIST="${2:-$SCRIPT_DIR/bbbc021_image_urls.txt}"

mkdir -p "$DEST"

if command -v wget >/dev/null 2>&1; then
  wget --continue --tries=5 --timeout=60 --waitretry=5 \
    --input-file "$LIST" --directory-prefix "$DEST"
elif command -v curl >/dev/null 2>&1; then
  while read -r url; do
    [ -z "$url" ] && continue
    fn="$DEST/${url##*/}"
    curl -L -C - --retry 5 --connect-timeout 30 -o "$fn" "$url"
  done < "$LIST"
else
  echo "ERROR: neither wget nor curl is installed" >&2
  exit 1
fi

missing=0
total=0
while read -r url; do
  [ -z "$url" ] && continue
  total=$((total + 1))
  fn="$DEST/${url##*/}"
  if [ ! -s "$fn" ]; then
    echo "MISSING: $fn"
    missing=$((missing + 1))
  fi
done < "$LIST"

echo "ZIPs present: $((total - missing))/$total in $DEST"
if [ "$missing" -gt 0 ]; then
  echo "Rerun this script to resume missing downloads." >&2
  exit 1
fi
