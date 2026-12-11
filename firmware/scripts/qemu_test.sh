#!/usr/bin/env bash
# Integration tests in QEMU: (1) normal 15 s pipeline run must print RESULT PASS and exit 0,
# (2) fault-injection build must be recovered by the hardware watchdog. Logs -> results/
set -euo pipefail
cd "$(dirname "$0")/.."
QEMU=${QEMU:-qemu-system-arm}
FLAGS="-M mps2-an385 -nographic -monitor none -serial stdio -semihosting-config enable=on,target=native -icount shift=3,align=off,sleep=off"
mkdir -p results
make -s all
make -s FAULT=1 all

echo "== [1/2] pipeline run (15 s virtual time) =="
set +e
timeout 180 $QEMU $FLAGS -kernel build/firmware.elf | tee results/run.log
rc=${PIPESTATUS[0]}
set -e
grep -q "RESULT PASS" results/run.log && [ "$rc" -eq 0 ] || { echo "pipeline test FAILED (rc=$rc)"; exit 1; }

echo "== [2/2] watchdog fault injection =="
set +e
timeout 120 $QEMU $FLAGS -kernel build/firmware_fault.elf | tee results/fault.log
rc=${PIPESTATUS[0]}
set -e
grep -q "RESULT WATCHDOG_RECOVERY PASS" results/fault.log && [ "$rc" -eq 0 ] || { echo "watchdog test FAILED (rc=$rc)"; exit 1; }

echo
echo "ALL QEMU TESTS PASSED. Metrics: grep RESULT results/run.log"
