"""SageMaker entry point Qwen4 — bf16/fp16 + FSDP LoRA (NF4 withdrawn).

Reworked per docs/QWEN4-35B-TRAINING-PLAN.md + coordinator decisions + codex
FSDP recipe (2026-12-13): FSDP2 manual fully_shard (Qwen4MoeTextDecoderLayer
only, bf16 param/fp32 reduce), PLE NGramEmbedding AlignDevicesHook cpu +
ignored_params (default ON), Run A r=64/alpha=128 (~82M trainable), expert
LoRA OFF (peft#4161 OPEN — Run B only), ceiling 1000, D1 20% trainer-side
replay + 3% LR re-warm, host-RAM >=113 GiB rank0 preflight (A3 per-host aggregate).
Decision A: TOKENS/step held at 8192 (bf16 4-rank seq1024 b2 accum1 / 2-rank
seq2048 b2 accum1 / 1-rank seq2048 b2 accum2; V100/fp16 1024 no-packing).
Decision B: save_only_model=False (full optimizer/scheduler resume).
D10: --holdout-shelves (default satellite_corpus,digest2600) excluded from
training; --frozen-eval + sha256 verify + 13-gram decontam wired (synthesis
later). val 2k = early-stop signal ONLY. CJ: uncensored, private-first.
Codex consolidated audit: ignored_params are nn.Parameter OBJECTS (PLE wrapper
class Qwen4MoeTextNGramEmbedding); FSDP2 handoff env (NO_WRAP, SHARDED_STATE_DICT);
single-card device_map DICT puts PLE on cpu (literal 'cuda' OOMs at load);
decontam RE-MEASURED (drop rate>=0.5 OR run>=100; quarantine [0.1,0.5)/[50,100);
>=4-run rule withdrawn); paraphrase = OFFLINE embedding NN pre-flight; fused-head
GO/NO-GO gate (trl _fused_forward, no logits); MERGE GATE aborts until
MERGE_QWEN4_DONE marker (--merge-done-marker).

On ml.g6e.12xlarge (4x L40S) this entry launches TORCHRUN with one rank per
GPU; single-GPU hosts run the script directly. Defaults resolve INSIDE
qlora_train_qwen4.py from WORLD_SIZE/dtype — hp values below are overrides.

JOB-SIDE REQUIREMENTS (the launch call, NOT this script):
    * CheckpointConfig={"S3Uri": "s3://<bucket>/qwen4-checkpoints",
      "LocalPath": "/opt/ml/checkpoints"} — /opt/ml/model is RESERVED
      (v1/v2 lesson). Best checkpoint + adapter also copied into
      /opt/ml/model → model.tar.gz.
    * training channel must carry BOTH combined_qwen4_corpus.jsonl AND the
      original combined_corpus.jsonl (D1 replay 20% is mixed trainer-side;
      the telesto merge excludes combined* files). Set replay_corpus hp to
      its mounted filename, or replay_fraction=0 to disable explicitly.

HYPERPARAMETERS (override auto-defaults):
    setup_only / time_step     gates (time_step → steps→hours→$ at hourly_rate)
    hourly_rate=15.0           g6e.12xlarge ≈ $15/h ($197.60 ≈ 13 h)
    dtype=bf16|fp16            fp16 for V100 (pluto)
    ple_on_cpu=true            PLE 38 GiB on CPU (pluto/RunPod; FSDP scaffold
                               pending codex wrap-policy PLE exclusion)
    no_fsdp=true               single-card A100-80GB path (with ple_on_cpu)
    packing / no_packing       force D3 packing on/off (auto: bf16 on, fp16 off)
    seq_len / grad_accum / lora_r / max_steps   recipe overrides
    replay_corpus=<filename>   original combined_corpus.jsonl in training channel
    replay_fraction=0.2        D1 (0 disables)
    fsdp_layer_cls=<name>      override auto-detected wrap class (TODO codex)
    lora_target_parameters     'off' disables D2 experts; patterns override
                               (auto: ON world>1, OFF world==1)

OTHER PATHS (no SageMaker):
    pluto:  torchrun --nproc_per_node=3 qlora_train_qwen4.py --dtype fp16 \
            --ple-on-cpu --replay-corpus … --corpus … --model-path … --time-step
            (NOTE: experts-on memory math tight on 32 GB V100s — consider
            --lora-target-parameters off there; coordinator flag pending)
    RunPod: python qlora_train_qwen4.py --ple-on-cpu --no-fsdp --time-step
Nothing launches until CJ picks compute; AWS quotas still PENDING.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))

def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *args])

# flash-attn may compile from source if no matching wheel: cap nvcc parallelism
# so the build doesn't OOM the host alongside everything else.
os.environ.setdefault("MAX_JOBS", "4")

print("=== installing torch 2.8.0+cu128 (satisfies pin torch>=2.6,<3) ===", flush=True)
pip("torch==2.8.0+cu128", "torchvision==0.23.0+cu128", "torchaudio==2.8.0+cu128",
    "--index-url", "https://download.pytorch.org/whl/cu128")
print("=== installing qwen4 training freeze (codex-audited pins) ===", flush=True)
pip("-r", os.path.join(HERE, "requirements-qwen4.txt"))

hp = {}
hp_path = "/opt/ml/input/config/hyperparameters.json"
if os.path.exists(hp_path):
    hp = json.load(open(hp_path))
print("hyperparameters:", json.dumps(hp), flush=True)

corpus_file = hp.get("corpus_file", "combined_qwen4_corpus.jsonl")
corpus = os.path.join("/opt/ml/input/data/training", corpus_file)
model_path = hp.get("model_path", "/opt/ml/input/data/base_model")

# GPU count: SageMaker sets SM_NUM_GPUS; fall back to torch's device count.
nproc = int(hp.get("nproc_per_node", os.environ.get("SM_NUM_GPUS", "0")) or 0)
if nproc <= 0:
    nproc = int(subprocess.check_output(
        [sys.executable, "-c", "import torch;print(torch.cuda.device_count())"]).strip() or 1)
nproc = max(1, nproc)
print("=== ranks: %d ===" % nproc, flush=True)

script = os.path.join(HERE, "qlora_train_qwen4.py")
if nproc > 1:
    cmd = [sys.executable, "-m", "torch.distributed.run",
           "--nproc_per_node", str(nproc), "--master_port", "29500", script]
else:
    cmd = [sys.executable, script]

cmd += [
    "--corpus", corpus,
    "--model-path", model_path,
    "--output-dir", "/opt/ml/checkpoints",   # CheckpointConfig LocalPath (S3 sync)
    "--final-dir", "/opt/ml/model",          # tarred into model.tar.gz at job end
    "--max-samples", str(hp.get("max_samples", "40000")),
    "--val-samples", str(hp.get("val_samples", "2000")),
    "--patience", str(hp.get("patience", "3")),
    "--save-total-limit", str(hp.get("save_total_limit", "6")),
    "--seed", str(hp.get("seed", "42")),
    "--dtype", str(hp.get("dtype", "bf16")),
    "--hourly-rate", str(hp.get("hourly_rate", "15.0")),
    "--replay-fraction", str(hp.get("replay_fraction", "0.2")),
]
# auto-resolved in the trainer unless explicitly overridden:
if hp.get("seq_len"):
    cmd += ["--seq-len", str(hp["seq_len"])]
if hp.get("batch_size"):
    cmd += ["--batch-size", str(hp["batch_size"])]
if hp.get("grad_accum"):
    cmd += ["--grad-accum", str(hp["grad_accum"])]
if hp.get("lora_r"):
    cmd += ["--lora-r", str(hp["lora_r"])]
if hp.get("param_path"):
    cmd += ["--param-path", str(hp["param_path"])]
if hp.get("val_eval_samples"):
    cmd += ["--val-eval-samples", str(hp["val_eval_samples"])]
# R10: forward WSD knobs.
if hp.get("wsd_steps"):
    cmd += ["--wsd-steps", str(hp["wsd_steps"])]
if hp.get("wsd_decay_steps"):
    cmd += ["--wsd-decay-steps", str(hp["wsd_decay_steps"])]
# T2/T1: audited selection files + prefiltered corpus.
for _f in ("train_texts", "val_texts", "replay_texts"):
    if hp.get(_f):
        cmd += ["--" + _f.replace("_", "-"), os.path.join("/opt/ml/input/data/training", str(hp[_f]))]
if str(hp.get("corpus_prefiltered", "false")).lower() == "true":
    cmd.append("--corpus-prefiltered")
# F1: recipe knobs only as explicit overrides (trainer auto-resolves lr/ceiling/
# cadence by param_path; entry defaults must NOT override).
if hp.get("max_steps"):
    cmd += ["--max-steps", str(hp["max_steps"])]
if hp.get("lr"):
    cmd += ["--lr", str(hp["lr"])]
if hp.get("eval_steps"):
    cmd += ["--eval-steps", str(hp["eval_steps"])]
if hp.get("save_steps"):
    cmd += ["--save-steps", str(hp["save_steps"])]
# F18: PLE on CPU everywhere; --no-ple-on-cpu removed.
if hp.get("replay_corpus"):
    cmd += ["--replay-corpus",
            os.path.join("/opt/ml/input/data/training", str(hp["replay_corpus"]))]
# D10 eval architecture
if hp.get("holdout_shelves") is not None:
    cmd += ["--holdout-shelves", str(hp["holdout_shelves"])]
if hp.get("frozen_eval"):
    cmd += ["--frozen-eval",
            os.path.join("/opt/ml/input/data/training", str(hp["frozen_eval"]))]
if hp.get("frozen_eval_sha256"):
    cmd += ["--frozen-eval-sha256", str(hp["frozen_eval_sha256"])]
# Y5: --decontam-ngram removed (constant 13-gram everywhere; no override).
# NEON (d): forward eval/val/sampler/resume args (were declared, never forwarded).
for _flag in ("general_val_corpus", "val_corpus", "gsm8k_val", "frozen_suite_dir", "shelf_weights"):
    if hp.get(_flag):
        _v = str(hp[_flag])
        if _flag in ("general_val_corpus", "val_corpus", "gsm8k_val", "frozen_suite_dir"):
            _v = os.path.join("/opt/ml/input/data/training", _v)
        cmd += ["--" + _flag.replace("_", "-"), _v]
if str(hp.get("resume", "false")).lower() == "true":
    cmd.append("--resume")
if str(hp.get("cooldown", "")).lower() == "false":
    cmd.append("--no-cooldown")
if hp.get("merge_done_marker"):
    cmd += ["--merge-done-marker", str(hp["merge_done_marker"])]
if hp.get("pre_cutoff_ids"):
    cmd += ["--pre-cutoff-ids",
            os.path.join("/opt/ml/input/data/training", str(hp["pre_cutoff_ids"]))]
# V10: forward --no-pre-cutoff (explicit opt-out); merge-marker default resolves to
# repo eval/MERGE_QWEN4_DONE which SHIPS WITH CODE (committed sentinel).
if str(hp.get("no_pre_cutoff", "false")).lower() == "true":
    cmd.append("--no-pre-cutoff")
if str(hp.get("allow_train_guard", "false")).lower() == "true":
    cmd.append("--allow-train-guard")
if hp.get("audited_selection_hash"):
    cmd += ["--audited-selection-hash", str(hp["audited_selection_hash"])]
if hp.get("target_tokens_per_step"):
    cmd += ["--target-tokens-per-step", str(hp["target_tokens_per_step"])]
if str(hp.get("packing", "")).lower() == "true":
    cmd.append("--packing")
elif str(hp.get("packing", "")).lower() == "false":
    cmd.append("--no-packing")
if str(hp.get("ple_on_cpu", "false")).lower() == "true":
    cmd.append("--ple-on-cpu")
if str(hp.get("no_fsdp", "false")).lower() == "true":
    cmd.append("--no-fsdp")
if hp.get("fsdp_layer_cls"):
    cmd += ["--fsdp-layer-cls", str(hp["fsdp_layer_cls"])]
if hp.get("lora_target_parameters"):
    cmd += ["--lora-target-parameters", str(hp["lora_target_parameters"])]
if str(hp.get("setup_only", "false")).lower() == "true":
    cmd.append("--setup-only")
if str(hp.get("time_step", "false")).lower() == "true":
    cmd.append("--time-step")
# C7: forward --time-warmup/--time-reps (were declared, never forwarded).
if hp.get("time_warmup"):
    cmd += ["--time-warmup", str(hp["time_warmup"])]
if hp.get("time_reps"):
    cmd += ["--time-reps", str(hp["time_reps"])]

# F5/F6/C5: SageMaker volume sizing — full_ft checkpoint = pruned trainable (~8GB)
# + masters.pt (1.326B*4B fp32 ~5.3GB) + inner_state.pt (AdamW exp_avg+exp_avg_sq
# fp32 ~10.6GB) ≈ 24GB; lora ~1GB. x save_total_limit + margin.
_pruned_gb = 1 if hp.get("param_path") == "lora" else 24  # C5: +masters+inner_state
_limit = int(hp.get("save_total_limit", "6"))
_vol_gb = _pruned_gb * _limit + 20
print("=== F5/F6/C5 volume sizing: VolumeSizeInGB >= %d (~%dGB/ckpt x %d + 20 margin; "
      "full_ft includes masters.pt+inner_state.pt) ===" % (_vol_gb, _pruned_gb, _limit), flush=True)

print("=== running:", " ".join(cmd), flush=True)
subprocess.check_call(cmd)
print("=== entry point qwen4 complete ===", flush=True)
