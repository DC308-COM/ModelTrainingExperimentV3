#!/usr/bin/env python3
"""Merge Qwen4 Run A selective full-FT weights (trainable_weights.pt) back into
the base BF16 safetensors directory to produce a servable HuggingFace checkpoint
for vLLM / llama.cpp / eval/run_eval.py (NEON staged 2026-12-14).

Guarantees:
  - Streams one shard at a time (low host RAM — never loads the full 113 GB
    base model into memory at once).
  - Casts FP32 master tensors from trainable_weights.pt back to each base
    tensor's original dtype (bf16) and verifies exact shape match.
  - Verifies 100% of tensors in trainable_weights.pt were matched & applied.
  - Copies untouched shards (e.g. pure frozen expert / PLE shards) verbatim
    without rewriting them, preserving byte-identical hashes on frozen weights.
"""
import argparse
import json
import os
import shutil
import time

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser(description="Merge selective full-FT trainable_weights.pt into base safetensors")
    ap.add_argument("--base-dir", required=True, help="Base HuggingFace model directory (with model.safetensors.index.json)")
    ap.add_argument("--trainable-pt", required=True, help="Path to trainable_weights.pt from qlora_train_qwen4.py full_ft")
    ap.add_argument("--out-dir", required=True, help="Output directory for merged servable checkpoint")
    ap.add_argument("--hardlink-untouched", action="store_true",
                    help="Hardlink untouched shards instead of copying (fast, same filesystem only).")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    idx_path = os.path.join(args.base_dir, "model.safetensors.index.json")
    if not os.path.exists(idx_path):
        raise RuntimeError(f"Expected sharded safetensors index at {idx_path}")
    index = json.load(open(idx_path))
    weight_map = index["weight_map"]

    print(f"Loading trainable weights from {args.trainable_pt}...", flush=True)
    trained = torch.load(args.trainable_pt, map_location="cpu", weights_only=True)
    # Strip any wrapper prefixes if present (e.g. _fsdp_wrapped_module / _checkpoint_wrapped_module)
    clean_trained = {}
    for k, v in trained.items():
        ck = k.replace("._checkpoint_wrapped_module.", ".").replace("_checkpoint_wrapped_module.", "")
        clean_trained[ck] = v
    trained = clean_trained
    print(f"Loaded {len(trained)} trainable tensors", flush=True)

    # H5: read delivery dtype tag from train_meta.json (fp16 soup vs fp32 non-cooldown)
    # and assert the delivered tensors match the tag; merge casts to base dtype either way.
    _meta_path = os.path.join(os.path.dirname(args.trainable_pt), "train_meta.json")
    if os.path.exists(_meta_path):
        _tag = json.load(open(_meta_path)).get("delivery_dtype")
        # K6: meta-present-but-UNTAGGED -> fail-CLOSED (regen must carry the tag; no
        # fails-open accept of an untagged meta).
        if _tag is None:
            raise RuntimeError("K6 DTYPE CONTRACT FAIL-CLOSED: train_meta.json present but "
                               "delivery_dtype tag MISSING (manifest regen clobbered it?) — "
                               "rejected; re-deliver with the H5/K6 tag carried into meta")
        _expect = {"fp16": torch.float16, "fp32": torch.float32}.get(_tag)
        if _expect is None:
            raise RuntimeError(f"K6 DTYPE CONTRACT: unknown delivery_dtype tag {_tag!r}")
        _bad = [k for k, v in trained.items() if v.dtype != _expect]
        if _bad:
            raise RuntimeError(f"H5 delivery_dtype tag {_tag} but {len(_bad)} tensors "
                               f"differ (first {_bad[:3]}); tag/contents mismatch")
        print(f"H5/K6 delivery_dtype tag verified: {_tag} ({len(trained)} tensors)", flush=True)
    else:
        # J4: dtype contract fail-CLOSED — abort on untagged legacy artifact (no
        # fails-open accept; the delivery dtype must be declared to merge safely).
        raise RuntimeError("J4 DTYPE CONTRACT FAIL-CLOSED: no train_meta.json delivery_dtype "
                           "tag beside trainable_weights.pt — untagged legacy artifact rejected "
                           "(re-deliver with H5 dtype tag)")

    # Map shard -> list of keys to patch
    shard_to_keys = {}
    for k, shard in weight_map.items():
        shard_to_keys.setdefault(shard, []).append(k)

    missing_in_base = [k for k in trained if k not in weight_map]
    if missing_in_base:
        raise RuntimeError(f"{len(missing_in_base)} trained keys not found in base weight_map: {missing_in_base[:5]}")

    applied = 0
    touched_shards = 0
    untouched_shards = 0

    for shard, keys in sorted(shard_to_keys.items()):
        src_shard = os.path.join(args.base_dir, shard)
        dst_shard = os.path.join(args.out_dir, shard)
        patch_keys = [k for k in keys if k in trained]
        if not patch_keys:
            if args.hardlink_untouched:
                if os.path.exists(dst_shard):
                    os.remove(dst_shard)
                os.link(src_shard, dst_shard)
            else:
                shutil.copy2(src_shard, dst_shard)
            untouched_shards += 1
            continue

        sd = load_file(src_shard, device="cpu")
        for k in patch_keys:
            base_t = sd[k]
            new_t = trained[k]
            if tuple(base_t.shape) != tuple(new_t.shape):
                raise RuntimeError(f"Shape mismatch on {k}: base={tuple(base_t.shape)} vs trained={tuple(new_t.shape)}")
            sd[k] = new_t.to(dtype=base_t.dtype).contiguous()
            applied += 1
        save_file(sd, dst_shard, metadata={"format": "pt"})
        touched_shards += 1
        print(f"  patched {shard} ({len(patch_keys)} tensors)", flush=True)

    assert applied == len(trained), f"Applied {applied} != {len(trained)} trained tensors"

    # Copy non-shard metadata / tokenizer / config files
    for fn in os.listdir(args.base_dir):
        if fn.endswith(".safetensors"):
            continue
        src_f = os.path.join(args.base_dir, fn)
        dst_f = os.path.join(args.out_dir, fn)
        if os.path.isfile(src_f):
            shutil.copy2(src_f, dst_f)

    print(
        f"MERGE_FULL_FT_DONE applied={applied} touched_shards={touched_shards} "
        f"untouched_shards={untouched_shards} out={args.out_dir} time={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
