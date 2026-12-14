#!/bin/bash
# PLUTO v3 smoke PRE-LAUNCH CHECK (check/report only — does NOT launch training).
# Mandatory checklist per coordinator 2026-12-14. Launch is gated on closure
# round 3 closing clean; this script verifies the host conditions and REPORTS.
# State-changing fleet actions need per-action CJ authorization (2026-11-13):
#   - STOP strata is covered by the approved inference-down trade.
#   - win11 VM / any other service: DO NOT TOUCH. If RAM short after strata stop,
#     HOLD the launch and report; never stop the VM autonomously.
set -u
echo "=== PLUTO PRE-LAUNCH CHECK $(date -Is) ==="

echo "--- earlyoom (must be active; pluto OOM-wedged from worker forks 2026-09-30) ---"
if systemctl is-active --quiet earlyoom 2>/dev/null; then
  echo "EARLYOOM_OK active"
else
  echo "EARLYOOM_FAIL not active — resolve before launch (do not auto-enable without authorization)"
fi

echo "--- strata status (stop is approved inference-down trade for the smoke) ---"
systemctl --user is-active strata-flashnext 2>/dev/null && echo "STRATA running (stop approved for smoke)" || echo "STRATA not running"

echo "--- MemAvailable (need >= rank0 bf16 load ~54GB + fp32 trainable upcast + margin) ---"
avail_kib=$(grep MemAvailable /proc/meminfo | awk '{print $2}')
avail_gib=$((avail_kib / 1048576))
echo "MemAvailable=${avail_gib} GiB"
NEED_GIB=70   # ~54GB bf16 base + ~5GB fp32 trainable + margin
if [ "$avail_gib" -ge "$NEED_GIB" ]; then
  echo "RAM_OK (${avail_gib} >= ${NEED_GIB} GiB)"
else
  echo "RAM_SHORT (${avail_gib} < ${NEED_GIB} GiB) — after stopping strata, if still short: HOLD launch + report. DO NOT stop win11 VM (needs explicit CJ authorization)."
fi

echo "--- dataloader_num_workers=0 enforced in lora_train_27b_v100.py (worker-fork OOM guard) ---"
grep -q "dataloader_num_workers=0" "$(dirname "$0")/../code/lora_train_27b_v100.py" && echo "WORKERS0_OK" || echo "WORKERS0_MISSING"

echo "--- NF4 sm70 + fla sm70 smokes: run scripts/v3-prep.sh (must PASS, exit non-zero on fail) ---"
echo "    (prep script runs the smokes; check its exit code before launch)"

echo "--- selection_hash must match audit_v2 or abort (trainer assert_selection_hash) ---"
echo "    (pass --audited-selection-hash from eval/manifest.json audit_v2.selection_hash)"

echo "=== PRE-LAUNCH CHECK DONE — launch ONLY after closure round 3 closes clean ==="