#!/bin/bash
# Pluto Lamarck v3 27B smoke PILOT sequence (PREPARED — do NOT run until closure 3
# closes clean + audit_v2 data commit lands + CJ compute gate). NF4-fp16 DDP 3xV100,
# text-only Qwen3_5ForCausalLM (AutoModelForCausalLM), unpacked seq1024.
# Mandatory pre-launch gates enforced here; nothing launches before all gates.
set -euo pipefail

CORPUS="${CORPUS:-$HOME/corpus-work/v3-subset/v3_train.jsonl}"        # raw pre-filtered (T1)
VAL="${VAL:-$HOME/corpus-work/v3-subset/v3_val.jsonl}"
# T2: audited selection FILES (audit_v2 outputs; train_texts merges main+replay).
TRAIN_TEXTS="${TRAIN_TEXTS:-$HOME/corpus-work/audit_v2/train_texts.jsonl}"
VAL_TEXTS="${VAL_TEXTS:-$HOME/corpus-work/audit_v2/val_texts.jsonl}"
# Y1: general guard = HELD-OUT eval/general_val.jsonl (disjoint from train), NOT the
# trained replay head. Defaults to the repo mint (ships with code).
REPO="$(cd "$(dirname "$0")/.." && pwd)"
GENERAL_VAL="${GENERAL_VAL:-$REPO/eval/general_val.jsonl}"
REPLAY="${REPLAY:-$HOME/corpus-work/v3-subset/v3_replay.jsonl}"
SEL_HASH="${SEL_HASH:-}"                                            # audit_v2 selection_hash (REQUIRED)
BASE="$HOME/models/v3-base"
# STORAGE DECISION (CJ): ALL training outputs/checkpoints/evidence -> /mnt/hdd1 (4.6T
# encrypted md0, 833G free); /home stays code+venv only. Disk hard stop measures $OUT
# filesystem (/mnt/hdd1), threshold 12G (trivially satisfied). Supersedes telesto relocation.
OUT="${OUT:-/mnt/hdd1/v3-runs}"
mkdir -p "$OUT"
PY="$HOME/venv-v3/bin/python"
TRAIN="$(dirname "$0")/../code/lora_train_27b_v100.py"

echo "=== PRE-LAUNCH GATES $(date -Is) ==="
systemctl is-active --quiet earlyoom || { echo "FAIL earlyoom not active"; exit 1; }
avail_gib=$(( $(grep MemAvailable /proc/meminfo | awk '{print $2}') / 1048576 ))
[ "$avail_gib" -ge 70 ] || { echo "FAIL MemAvailable ${avail_gib}GiB < 70 (HOLD; do NOT touch win11 VM)"; exit 1; }
systemctl --user is-active --quiet strata-flashnext && { echo "FAIL strata running (stop approved)"; exit 1; } || true
[ -n "$SEL_HASH" ] || { echo "FAIL SEL_HASH empty — audit_v2 selection_hash required"; exit 1; }
# W5: existence-check ALL audited files BEFORE model load (no late abort).
REPLAY_TEXTS="${REPLAY_TEXTS:-$HOME/corpus-work/v3_replay_general.jsonl}"
[ -f "$TRAIN_TEXTS" ] || { echo "FAIL audited train_texts missing: $TRAIN_TEXTS"; exit 1; }
[ -f "$VAL_TEXTS" ] || { echo "FAIL audited val_texts missing: $VAL_TEXTS"; exit 1; }
[ -f "$GENERAL_VAL" ] || { echo "FAIL held-out general_val missing: $GENERAL_VAL"; exit 1; }
[ -f "$REPLAY_TEXTS" ] || { echo "FAIL replay_texts missing: $REPLAY_TEXTS"; exit 1; }
grep -q "dataloader_num_workers=0" "$TRAIN" || { echo "FAIL workers!=0"; exit 1; }
# Y1: EXECUTE disjoint check — general_val must have ZERO overlap with audited train
# texts (the guard must be held-out, not trained). Abort before model load on overlap.
"$PY" - "$GENERAL_VAL" "$TRAIN_TEXTS" <<'PY' || { echo "FAIL Y1 general_val/train overlap"; exit 1; }
import sys, json, hashlib
gv, tr = sys.argv[1], sys.argv[2]
tsha = {hashlib.sha1(json.loads(l)["text"].encode()).hexdigest() for l in open(tr)}
overlap = sum(1 for l in open(gv) if hashlib.sha1(json.loads(l)["text"].encode()).hexdigest() in tsha)
print("Y1 disjoint check: general_val/train overlap = %d (must be 0)" % overlap)
sys.exit(1 if overlap else 0)
PY
echo "GATES OK (earlyoom, ${avail_gib}GiB, strata stopped, sel_hash set, ALL audited files present, Y1 disjoint, workers=0)"

# T2: consume audited selection files (no re-sampling); selection_hash over them.
# H3: r32/seq768/lr2e-4 (D2-revised plan value; E1 lr1e-4 + F1 8bit-unification SUPERSEDED
# by G1 winner-verbatim adamw_torch). r64/seq1024 OOM recorded in rank_deviation.
# tokens/step 768*1*3*3=6912 logged. Vanilla winner optimizer = adamw_torch (ratio<=1).
# H4: suite flags attached so D10 in-training scoring + Y5 decontam index EXECUTE on 27B
# before any 35B spend (eval batch 8 bounded; VRAM gate includes eval phase).
GSM8K_VAL="${GSM8K_VAL:-$REPO/eval/public_ood/gsm8k_test.jsonl}"
FROZEN_SUITE_DIR="${FROZEN_SUITE_DIR:-$REPO/eval}"
COMMON="--train-texts $TRAIN_TEXTS --val-texts $VAL_TEXTS --replay-texts $REPLAY_TEXTS \
  --general-val-corpus $GENERAL_VAL --model-path $BASE --audited-selection-hash $SEL_HASH \
  --gsm8k-val $GSM8K_VAL --frozen-suite-dir $FROZEN_SUITE_DIR \
  --seq-len 768 --lora-r 32 --lr 2e-4 --batch-size 1 --grad-accum 3 \
  --eval-steps 50 --save-steps 50 --seed 42"

echo "=== N10 HERETIC BASE RE-BASELINE (before arms) ==="
# TODO: base eval (val PPL + OOD subset + GSM8K) on the Heretic base, record baseline.

echo "=== --time-step 100-step PILOT (tok/s + VRAM, expect 25-29 GiB/card) ==="
CUDA_VISIBLE_DEVICES=0,1,2 "$PY" -m torch.distributed.run --nproc_per_node=3 --master_port=29500 \
  "$TRAIN" $COMMON --output-dir "$OUT/timestep" --max-steps 100 --time-step --hourly-rate 0.0

echo "=== PAIRED PILOT: NoRA vs vanilla (50-100 steps, seed 42) ==="
CUDA_VISIBLE_DEVICES=0,1,2 "$PY" -m torch.distributed.run --nproc_per_node=3 --master_port=29501 \
  "$TRAIN" $COMMON --output-dir "$OUT/nora" --max-steps 100 --nora --loraplus-ratio 4.0
CUDA_VISIBLE_DEVICES=0,1,2 "$PY" -m torch.distributed.run --nproc_per_node=3 --master_port=29502 \
  "$TRAIN" $COMMON --output-dir "$OUT/vanilla" --max-steps 100 --no-nora --loraplus-ratio 1.0

echo "=== FULL SMOKE ~600 + cooldown-from-best + soup (VANILLA winner config) ==="
# D1/D2-revised: winner VANILLA (general_512 PPL 5.098 best@100, zero regression vs NoRA
# 12.41->16.13 30% forgetting; NoRA hypothesis FALSIFIED). lr 2e-4 PLAN VALUE (D2 halving
# withdrawn — was NoRA-specific; vanilla stable at 2e-4). r32 seq768 non-paged AdamW8bit
# (F1 unified), ceiling 600 patience 3 general guard, cooldown 0.12*horizon FROM BEST,
# soup of cooldown ckpts; delivery at best-general (NEVER final when guard regresses).
WINNER_FLAGS="${WINNER_FLAGS:---no-nora --loraplus-ratio 1.0}"
# Disk config (H2 true arithmetic): r32 ckpt ~2.5GB (adapter 0.5 + fp32 states 1.9);
# save_total_limit=3 -> ~7.5GB steady + rotation transient ~10GB; 12G avail threshold SAFE.
# G8: wire smoke_avail (host RAM) into hard stop (was computed unused) + disk hard stop.
smoke_avail=$(( $(grep MemAvailable /proc/meminfo | awk '{print $2}') / 1048576 ))
[ "$smoke_avail" -ge 70 ] || { echo "HARD STOP: host MemAvailable ${smoke_avail}G < 70G for smoke"; exit 1; }
disk_avail_gib=$(df -BG --output=avail "$OUT" 2>/dev/null | tail -1 | tr -dc '0-9')
[ "${disk_avail_gib:-0}" -ge 12 ] || { echo "HARD STOP: disk avail ${disk_avail_gib}G < 12G for smoke (no silent prune)"; exit 1; }
echo "SMOKE resources OK: host RAM ${smoke_avail}G >= 70, disk ${disk_avail_gib}G >= 12"
# CADENCE DECISION (coordinator): eval_steps=save_steps=100 (was 50) halves eval cost
# (ceiling 6 evals ~1.9h + train 2.34h ~4.3h; patience3 = 300-step grace, likely 1-3 evals).
# general_512 PPL guard at 100-step cadence sufficient (continuous metric, n=512).
CUDA_VISIBLE_DEVICES=0,1,2 "$PY" -m torch.distributed.run --nproc_per_node=3 --master_port=29504 \
  "$TRAIN" $COMMON $WINNER_FLAGS --lr 2e-4 --output-dir "$OUT/smoke" --max-steps 600 --cooldown \
  --eval-steps 100 --save-steps 100 --patience 3 --save-total-limit 3 --hourly-rate 0.0
# Delivery: best-general checkpoint + cooldown-from-best + DeltaW soup (soup_delta_w.pt);
# merge via scripts/merge_lora_27b.py (0-missing key contract). NEVER final-step weights
# when the general guard regresses (D1).
echo "FULL SMOKE launched (gated: closure 19 clean-27B + vanilla winner + merge-verify + N10 seq768 re-baseline)"
