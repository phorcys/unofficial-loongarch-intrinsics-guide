#!/bin/sh
# Run the arch probe, one arm per submission (the mask file is shared state, so
# a single submission carrying every arm changes what the later ones read).
set -e
cd "$(dirname "$0")"
stamp=$(date +%Y%m%dT%H%M%S)
mkdir -p build
out=build/arch-sweep-$stamp.log
: > "$out"
dmesg 2>/dev/null | tail -20 > build/arch-$stamp.dmesg-before || true
for a in $(seq 0 19); do
  LGPU_DRM_API=v2 LGPU_CS_GROUP=32,1,1 timeout 120 ./build/lgpu-gpu arch "$a" >> "$out" 2>&1 || echo "arm $a failed" >> "$out"
done
LGPU_DRM_API=v2 LGPU_CS_GROUP=24,1,1 timeout 120 ./build/lgpu-gpu arch 0 \
  > build/arch24-$stamp.log 2>&1 || true
dmesg 2>/dev/null | tail -20 > build/arch-$stamp.dmesg-after || true
grep -v '^  lanes' "$out" | grep -vE '^(#|arm)' | cut -c1-60
echo
echo "-- 32 lanes: $out, 24 lanes: build/arch24-$stamp.log"
if diff -q build/arch-$stamp.dmesg-before build/arch-$stamp.dmesg-after >/dev/null; then
  echo "-- dmesg unchanged"
else
  echo "-- dmesg CHANGED:"
  diff build/arch-$stamp.dmesg-before build/arch-$stamp.dmesg-after || true
fi
