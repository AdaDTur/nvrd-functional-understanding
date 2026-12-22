#!/bin/bash
# Refresh embodied/thor_local/ -- the folder the user rsyncs to their Mac to run view_local.py.
# Copies the viewer script and, for each object id given (or every asset that has an AI2-THOR
# conversion if none are given), its thor/<id>.json + albedo.png + normal.png. Objects no longer
# listed are removed, so the Mac side stays an exact mirror with `rsync --delete`.
#
# Usage (from nvrd/):  bash embodied/thor/make_local_bundle.sh [id ...]
# Mac side:            rsync -avz --delete <user>@blender09.cs.illinois.edu:/shared/nas/data/m1/adadt2/nvrd/embodied/thor_local/ ~/thor_local/
set -euo pipefail
EMB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$EMB/thor_local"
ids=("$@")
if [ ${#ids[@]} -eq 0 ]; then
    for j in "$EMB"/assets/*/thor/*.json; do
        id="$(basename "$(dirname "$(dirname "$j")")")"
        [ "$(basename "$j")" = "$id.json" ] && ids+=("$id")
    done
fi
mkdir -p "$OUT/assets"
cp "$EMB/thor/view_local.py" "$OUT/"
for d in "$OUT"/assets/*/; do  # drop objects that are no longer in the bundle
    [ -d "$d" ] || continue
    keep=0; for id in "${ids[@]}"; do [ "$(basename "$d")" = "$id" ] && keep=1; done
    [ $keep -eq 1 ] || rm -r "$d"
done
for id in "${ids[@]}"; do
    src="$EMB/assets/$id/thor"
    mkdir -p "$OUT/assets/$id"
    cp "$src/$id.json" "$src/albedo.png" "$src/normal.png" "$OUT/assets/$id/"
done
echo "thor_local: ${ids[*]}  ($(du -sh --apparent-size "$OUT" | cut -f1))"
echo "Run on the Mac: python -i view_local.py $(printf 'assets/%s ' "${ids[@]}")"
