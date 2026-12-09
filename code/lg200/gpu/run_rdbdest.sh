#!/bin/sh
# Run the rdbdest probe, keep the log, and print the verdict.
set -e
cd "$(dirname "$0")"
stamp=$(date +%Y%m%dT%H%M%S)
out=build/rdbdest-$stamp.log
mkdir -p build
dmesg 2>/dev/null | tail -20 > build/rdbdest-$stamp.dmesg-before || true
LGPU_CS_GROUP=32,1,1 timeout 120 ./build/lgpu-gpu rdbdest "$@" | tee "$out"
dmesg 2>/dev/null | tail -20 > build/rdbdest-$stamp.dmesg-after || true
echo
python3 rdbdest_verdict.py "$out"