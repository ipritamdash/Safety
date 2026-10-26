"""Arm C step 4: fine-tune the Tengyunw EAGLE3 head on one λ mix and export it for SGLang.

Writes a SpecForge offline config (the shape of ``examples/configs/offline/colocated/
qwen3-8b-eagle3-offline.yaml``), runs ``specforge train -c`` and then ``specforge export --to
sglang``. The head is warm-started from Tengyunw's weights (``model.draft_checkpoint_path``) and
keeps its frozen draft vocabulary (the ``t2d``/``d2t`` mapping splice.py extracted). SpecForge
refuses a warm start with any unexpected or missing non-embedding tensor, so a mismatched
checkpoint fails here instead of training from scratch.

Usage (compute node, specforge environment):
  python cluster/armc/train.py --run $RUN --lam 0.3 --target $T --tengyunw <snapshot>
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import TypedDict


class ModelSection(TypedDict):
    target_model_path: str
    draft_model_config: str
    draft_checkpoint_path: str
    target_backend: str
    embedding_key: str
    vocab_mapping_path: str
    torch_dtype: str


class DataSection(TypedDict):
    hidden_states_path: str
    max_length: int
    chat_template: str
    cache_dir: str


class TrainingSection(TypedDict):
    strategy: str
    num_epochs: int
    batch_size: int
    learning_rate: float
    max_grad_norm: float
    ttt_length: int
    attention_backend: str
    tp_size: int
    save_interval: int
    log_interval: int
    dist_timeout: int
    seed: int


class TrainerSection(TypedDict):
    nnodes: int
    nproc_per_node: int


class DeploymentSection(TypedDict):
    mode: str
    trainer: TrainerSection


class TrainConfig(TypedDict):
    """The SpecForge training config this script writes out as ``config.yaml``."""

    model: ModelSection
    data: DataSection
    training: TrainingSection
    run_id: str
    output_dir: str
    deployment: DeploymentSection


def config(args: argparse.Namespace, tag: str) -> TrainConfig:
    run = args.run.resolve()
    return {
        "model": {
            "target_model_path": args.target,
            # Tengyunw's config.json is identical to SpecForge's configs/qwen3-8b-eagle3.json.
            "draft_model_config": str(args.tengyunw / "config.json"),
            "draft_checkpoint_path": str(args.tengyunw),
            "target_backend": "sglang",
            "embedding_key": "model.embed_tokens.weight",
            "vocab_mapping_path": str(run / "train" / "vocab_mapping.pt"),
            "torch_dtype": "bfloat16",
        },
        "data": {
            "hidden_states_path": str(run / "train" / tag),
            "max_length": 4096,
            "chat_template": "qwen3-instruct",
            "cache_dir": str(run / "cache" / tag),
        },
        "training": {
            "strategy": "eagle3",
            "num_epochs": args.epochs,
            "batch_size": 1,
            "learning_rate": args.lr,
            "max_grad_norm": 0.5,
            "ttt_length": 7,
            "attention_backend": "flex_attention",
            "tp_size": 1,
            "save_interval": 0,
            "log_interval": 50,
            "dist_timeout": 20,
            "seed": args.seed,
        },
        "run_id": f"armc-{tag}",
        "output_dir": str(run / "ckpt" / tag),
        "deployment": {"mode": "local_colocated", "trainer": {"nnodes": 1, "nproc_per_node": 1}},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--tengyunw", type=Path, required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tag = f"lam{args.lam:g}"
    cfg = config(args, tag)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    # JSON is valid YAML, and SpecForge reads the file with a YAML loader.
    path = out / "config.yaml"
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"+ specforge train -c {path}", flush=True)
    subprocess.run(["specforge", "train", "-c", str(path)], check=True)

    export = args.run.resolve() / "export" / tag
    cmd = [
        "specforge",
        "export",
        "--to",
        "sglang",
        "--checkpoint",
        str(out),
        "--draft-config",
        cfg["model"]["draft_model_config"],
        "--output-dir",
        str(export),
        "--vocab-mapping",
        cfg["model"]["vocab_mapping_path"],
    ]
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"exported {tag} to {export}", flush=True)


if __name__ == "__main__":
    main()
