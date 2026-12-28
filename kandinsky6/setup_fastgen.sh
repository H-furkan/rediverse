#!/usr/bin/env bash
# Prepare FastGen for the Kandinsky 6.0 FastGen-PDD student: clone NVlabs/FastGen (Apache-2.0) at the pinned commit into
# third_party/FastGen-k6 (sdxl/ uses another commit in third_party/FastGen) and add the one configuration file of
# kandinsky6/fastgen_overlay. No upstream file is modified; see REDIVERSE_OVERLAY.md inside the checkout.
#
#   bash kandinsky6/setup_fastgen.sh                    # -> third_party/FastGen-k6
#   bash kandinsky6/setup_fastgen.sh /path/to/FastGen   # another location: export FASTGEN_K6_DIR=/path/to/FastGen
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
DEST="${1:-$ROOT/third_party/FastGen-k6}"
REPO=https://github.com/NVlabs/FastGen
COMMIT=21ac80c78c6cf9b84025ce1443f4c71544a6aaff
OVERLAY="$HERE/fastgen_overlay"

if [ ! -d "$DEST/.git" ]; then
  mkdir -p "$(dirname "$DEST")"
  git clone "$REPO" "$DEST"
fi
DEST="$(cd "$DEST" && pwd)"
git -C "$DEST" cat-file -e "$COMMIT^{commit}" 2>/dev/null || git -C "$DEST" fetch origin
git -C "$DEST" checkout -q "$COMMIT"

# the overlay only adds files: refuse to overwrite anything tracked upstream
cd "$OVERLAY"
while IFS= read -r f; do
  f="${f#./}"
  if git -C "$DEST" cat-file -e "$COMMIT:$f" 2>/dev/null; then
    echo "error: $f exists in FastGen $COMMIT; the overlay must not replace upstream files" >&2
    exit 1
  fi
done < <(find . -type f ! -name '*.pyc' ! -path '*/__pycache__/*')
tar -C "$OVERLAY" -cf - --exclude=__pycache__ --exclude='*.pyc' . | tar -C "$DEST" -xf -

echo "FastGen $COMMIT ready at $DEST with the ReDiverse overlay:"
(cd "$OVERLAY" && find . -type f ! -name '*.pyc' ! -path '*/__pycache__/*' | sed 's|^\./|  |' | sort)
