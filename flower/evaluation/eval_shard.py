"""Sharded CALVIN ABC->D evaluation runner.

Splits the deterministic 1000-sequence eval set into a [seq_start, seq_end) slice
so multiple GPUs can run disjoint shards in parallel. Each shard writes its raw
per-sequence results (list of ints in [0,5]) to a JSON file. Merge afterwards with
merge_shards.py. Aggregate metrics (avg_seq_len, chain success rates) are identical
to a single-process run because get_sequences(1000) is deterministic and each
sequence's physics seed depends only on its own initial condition, not its index.
"""
from pathlib import Path
import json
import os
import sys
import time

import hydra
import numpy as np
from pytorch_lightning import seed_everything

sys.path.insert(0, Path(__file__).absolute().parents[2].as_posix())
from flower.evaluation.multistep_sequences import get_sequences
from flower.evaluation.utils import get_default_mode_and_env
from flower.evaluation.flower_evaluate import evaluate_sequence, count_success


@hydra.main(config_path="../../conf", config_name="eval_calvin")
def main(cfg):
    seed_everything(0, workers=True)

    seq_start = int(cfg.get("seq_start", 0))
    seq_end = int(cfg.get("seq_end", cfg.num_sequences))
    out_file = cfg.get("shard_out", None)
    max_subtasks = int(cfg.get("max_subtasks", 5))  # truncate each chain to first N subtasks (1 = L1 only)

    model, env, _, lang_embeddings = get_default_mode_and_env(
        cfg.train_folder,
        cfg.dataset_path,
        cfg.checkpoint,
        env=None,
        lang_embeddings=None,
        eval_cfg_overwrite=cfg.eval_cfg_overwrite,
        device_id=cfg.device,
    )
    model = model.to(cfg.device)
    if cfg.num_sampling_steps is not None:
        model.num_sampling_steps = cfg.num_sampling_steps
    if cfg.multistep is not None:
        model.multistep = cfg.multistep
    print("sampling_steps / multistep:", model.num_sampling_steps, model.multistep)
    model.eval()

    task_oracle = hydra.utils.instantiate(cfg.tasks)
    val_annotations = cfg.annotations

    all_sequences = get_sequences(cfg.num_sequences)
    shard = all_sequences[seq_start:seq_end]
    print(f"Shard [{seq_start}:{seq_end}] -> {len(shard)} sequences | max_subtasks={max_subtasks}")

    results = []
    t0 = time.time()
    for k, (initial_state, eval_sequence) in enumerate(shard):
        eval_sequence = eval_sequence[:max_subtasks]
        result = evaluate_sequence(
            env, model, task_oracle, initial_state, eval_sequence,
            lang_embeddings, val_annotations, cfg, record=False, rollout_video=None, i=seq_start + k,
        )
        results.append(int(result))
        done = k + 1
        sr = count_success(results)
        avg = sum(sr) / len(sr) * 5
        elapsed = time.time() - t0
        eta = elapsed / done * (len(shard) - done)
        print(f"[{seq_start}:{seq_end}] {done}/{len(shard)} | avg_len(so far)={avg:.3f} | "
              f"elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m", flush=True)

    if out_file is None:
        out_file = f"shard_{seq_start}_{seq_end}.json"
    out_path = Path(cfg.log_dir) / out_file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"seq_start": seq_start, "seq_end": seq_end, "results": results}, f)
    print(f"Saved shard results to {out_path}")
    print(f"Shard avg_seq_len = {np.mean(results):.4f}")


if __name__ == "__main__":
    os.environ["PL_TORCH_DISTRIBUTED_BACKEND"] = "gloo"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    main()
