# full-smoke final evidence — 2026-12-15

## Run

- Host: pluto, 3× V100, `code/lora_train_27b_v100.py`, `torch.distributed.run --nproc_per_node=3 --master_port=29507`.
- Config: Qwen3.8-27B-based v3 LoRA r32, seq 768, lr 2e-4, LoRA+ ratio 1.0 (winner-verbatim `adamw_torch`), `--max-steps 600`, eval/save every 100, `save-total-limit 3`, patience 3, WSD warmup 18 / decay 90, cooldown enabled.
- Output: `/mnt/hdd1/v3-runs/full-smoke` on pluto.
- Telesto watchdog logged `state RUNNING -> DONE alive=3 final=True latest=600` at 2026-12-15T10:24:22+00:00.

## Result

- Reached the full **600/600** steps; no early stop. Because `global_step == max_steps`, the script's cooldown branch (`global_step < max_steps`) did **not** run. No `phase.json` files and no `soup_delta_w.pt` were produced.
- Best checkpoint: `checkpoint-600` (metric `eval_val_general_512_loss`).
- general-512 PPL by eval step: 100 = 5.1007, 200 = 5.0676, 300 = 5.0664, 400 = 5.0679, 500 = 5.0567, **600 = 5.0322**. `eval_general_512_regression = 0.0` at 600.
- Final evals at 600: `eval_val_general_512_loss = 1.61586`, `eval_val_all_loss = 1.63961`.
- GSM8K remained report-only (0/100 at step 500, Wilson 95% upper bound 0.037), as expected for the abliterated base; no hard stop.

## Deliverables

- `adapter_model.safetensors`: 933,959,152 bytes, 992 LoRA tensors, sha256 `0944637dd8651b5a72704b511ff046321d014b4eff2e38c4c82082b0b857ce6e`. Byte-identical to `checkpoint-600/adapter_model.safetensors`.
- Saved alongside: `adapter_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `training_args.bin`, `README.md`.
- Retained checkpoints after rotation: 400, 500, 600.
- **No soup and no merge.** `scripts/merge_lora_27b.py` takes `--soup`, which this run did not produce. No GPU/merge job was started without CJ's order.

## Caveat at verification time

At 2026-12-15 04:26 CST (~2 minutes after the DONE marker), PIDs 1097745 and 1097746 (DDP ranks 1 and 2) were still `R`, ~100% CPU, ~99% GPU, holding ~30 GiB on GPUs 1 and 2; rank 0 (PID 1097744) had exited and the launcher (1097731) was still alive. No `novel_judged.json` was present. The final adapter artifact was already complete and validated at that point. No process was killed or signalled.

Rechecked at 2026-12-15 10:58 UTC (~34 minutes after DONE): both PIDs still `Rsl` at 99.6% CPU, GPUs 1/2 still 98–99% with ~30 GiB each, and still no `novel_judged.json`. The two ranks appear wedged after rank 0 exited; cleanup needs CJ's order. Update this note if/when they exit.

## Evidence files

`full-smoke-checkpoint-{100,200,300,400,500,600}.trainer_state.json` — copies of `trainer_state.json` from each checkpoint directory on pluto.
