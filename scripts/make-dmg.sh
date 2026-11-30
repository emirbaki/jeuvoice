#!/usr/bin/env bash
# Makes the macOS app bundle and disk image on an Apple Silicon Mac.
#
#   scripts/make-dmg.sh
#
# Output: dist/macos/JeuVoice.app and dist/macos/JeuVoice_<version>_aarch64.dmg.
# The macOS build has no voice engine: the voice runs on the CUDA kernels only.
# The app transcribes with whisper.cpp on Metal and trains on Kaggle.
# It never touches ~/Documents/JeuVoice or the app data folder.
# Signing and notarization: see packaging/macos/README.md.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "Run this script on an Apple Silicon Mac." >&2
    exit 1
fi

OUT="$REPO/dist/macos"
RES="$OUT/resources"

echo "1/4 Build the release app (whisper uses Metal on macOS)."
MACOSX_DEPLOYMENT_TARGET=13.0 cargo build --release -p jeuvoice-app

echo "2/4 Collect the resources in $RES."
rm -rf "$OUT"
mkdir -p "$RES"
cp -R "$REPO/assets" "$RES/assets"

for rel in assets/presets assets/recipes; do
    [[ -e "$RES/$rel" ]] || { echo "the bundle is incomplete: $rel is missing" >&2; exit 1; }
done

echo "3/4 Make the packager config."
VERSION="$(cargo metadata --no-deps --format-version 1 \
    | python3 -c 'import json,sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"]=="jeuvoice-app"))')"
cat > "$OUT/packager.json" <<EOF
{
  "name": "jeuvoice-app",
  "productName": "JeuVoice",
  "version": "$VERSION",
  "identifier": "com.jeu.jeuvoice",
  "description": "Speech, transcription and voice training in one window.",
  "outDir": "$OUT",
  "binariesDir": "$REPO/target/release",
  "binaries": [{ "path": "jeuvoice-app", "main": true }],
  "formats": ["app", "dmg"],
  "resources": [
    "$RES/assets"
  ],
  "macos": {
    "minimumSystemVersion": "13.0",
    "infoPlistPath": "$REPO/packaging/macos/Info.plist"
  }
}
EOF

echo "4/4 Make JeuVoice.app and the dmg."
cargo packager --config "$OUT/packager.json"

echo
echo "Done:"
ls -1 "$OUT" | grep -E '\.(app|dmg)$' | sed "s|^|  $OUT/|"
echo "Next: sign and notarize (packaging/macos/README.md), then test on a clean user account."
