"""Generate MeSH-overlap pairs and train a bi-encoder or cross-encoder.

The data generator creates document-disjoint train/dev/test splits by PMID.
Cross-encoder training regresses directly on the generated similarity score.
Bi-encoder training supports binary ContrastiveLoss and OnlineContrastiveLoss
examples: pairs at or above --positive-threshold are positive, pairs at or below
--negative-threshold are negative, and intermediate pairs are omitted. Cosine and
cross-encoder training can use --with-bin-sampling to balance scores within batches. The generated
dev/test files are saved for later evaluation; sbert_training.py currently trains on train only.

Examples
--------
    # Bi-encoder, binary positives/negatives from Jaccard scores
    python scripts/train_mesh_similarity.py bi-encoder \\
        --model-name UMCU/MedRoBERTa.nl \\
        --parquet-path data/pubmed.parquet \\
        --output-dir output/mesh-bi \\
        --dev-fraction 0.05 --test-fraction 0.05 \\
        --positive-threshold 0.75 --negative-threshold 0.25

    # Bi-encoder cosine regression with balanced score bins per batch
    python scripts/train_mesh_similarity.py bi-encoder \\
        --model-name UMCU/MedRoBERTa.nl \\
        --output-dir output/mesh-bi-cosine \\
        --bi-objective cosine --with-bin-sampling

    # Cross-encoder, direct score regression
    python scripts/train_mesh_similarity.py cross-encoder \\
        --model-name cross-encoder/ms-marco-MiniLM-L-6-v2 \\
        --output-dir output/mesh-cross --seed-num 100000 --with-bin-sampling

    # Generate/stage the datasets without starting model training
    python scripts/train_mesh_similarity.py bi-encoder --prepare-only \\
        --output-dir output/mesh-bi-data
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

_mesh_generator = import_module(
    f"{__package__}.generate_IOU_training_set_mesh"
    if __package__
    else "generate_IOU_training_set_mesh"
)
DEFAULT_HF_DATASET = _mesh_generator.DEFAULT_HF_DATASET
MeshPairGenerator = _mesh_generator.MeshPairGenerator
load_documents = _mesh_generator.load_documents

logger = logging.getLogger("train_mesh_similarity")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate MeSH-overlap pair data and train a Sentence Transformers model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("mode", choices=["bi-encoder", "cross-encoder"])
    parser.add_argument("--model-name", default=None, help="HF model name or local model directory")
    parser.add_argument("--output-dir", required=True, help="Directory for the trained model")
    parser.add_argument("--data-dir", default=None, help="Directory for generated split JSONL files")
    parser.add_argument("--prepare-only", action="store_true", help="Generate split data without starting training")

    data = parser.add_argument_group("source data")
    data.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET)
    data.add_argument("--hf-split", default="train")
    data.add_argument("--parquet-path", default=None, help="Local parquet file, directory or glob")
    data.add_argument("--id-column", default="pmid")
    data.add_argument("--text-column", default="text")
    data.add_argument("--ids-column", default="meta_mesh_ids")

    filt = parser.add_argument_group("document filters and MeSH ids")
    filt.add_argument("--min-text-length", type=int, default=16)
    filt.add_argument("--min-ids", type=int, default=2)
    filt.add_argument("--qualifier-mode", choices=["drop", "keep", "attach"], default="drop")
    filt.add_argument("--exclude-ids", nargs="*", default=None)

    pairs = parser.add_argument_group("pair generation")
    pairs.add_argument("--seed-num", type=int, default=100_000)
    pairs.add_argument("--pairs-per-seed", type=int, default=10)
    pairs.add_argument("--similarity", choices=["jaccard", "dice", "overlap", "cosine", "tversky"], default="jaccard")
    pairs.add_argument("--tversky-alpha", type=float, default=0.5)
    pairs.add_argument("--tversky-beta", type=float, default=0.5)
    pairs.add_argument("--idf-weighting", action="store_true")
    pairs.add_argument("--sampling", choices=["stratified", "top", "random"], default="stratified")
    pairs.add_argument("--n-bins", type=int, default=10)
    pairs.add_argument("--max-candidates", type=int, default=2000)
    pairs.add_argument("--num-random", type=int, default=50)
    pairs.add_argument("--min-score", type=float, default=0.0)
    pairs.add_argument("--max-score", type=float, default=1.0)
    pairs.add_argument("--random-state", type=int, default=42)

    split = parser.add_argument_group("document-disjoint split")
    split.add_argument("--dev-fraction", type=float, default=0.05)
    split.add_argument("--test-fraction", type=float, default=0.05)
    split.add_argument("--split-salt", type=int, default=0)

    bi = parser.add_argument_group("bi-encoder labeling")
    bi.add_argument(
        "--bi-objective",
        choices=["contrastive", "online-contrastive", "mnrl", "cosine"],
        default="contrastive",
    )
    bi.add_argument(
        "--positive-threshold",
        type=float,
        default=0.75,
        help="Positive contrastive pairs require score strictly greater than this value.",
    )
    bi.add_argument(
        "--negative-threshold",
        type=float,
        default=0.25,
        help="Negative contrastive pairs require score strictly less than this value.",
    )


    train = parser.add_argument_group("training settings")
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Trainer batch size (defaults to 32 for bi-encoder and 16 for cross-encoder)",
    )
    train.add_argument("--learning-rate", type=float, default=2e-5)
    train.add_argument("--warmup-ratio", type=float, default=0.1)
    train.add_argument("--max-seq-length", type=int, default=512)
    train.add_argument("--write-batch-size", type=int, default=10_000, help="Pair rows buffered per JSONL write batch")
    train.add_argument("--attn-implementation", choices=["eager", "sdpa", "flash_attention_2"], default="eager")
    train.add_argument("--use-amp", action="store_true")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--no-save-every-epoch", action="store_true")
    train.add_argument("--validate-token-ids", action="store_true")
    train.add_argument(
        "--with-bin-sampling",
        action="store_true",
        help="Balance score bins in each training batch (bi-encoder cosine or cross-encoder)",
    )

    wandb = parser.add_argument_group("Weights & Biases")
    wandb.add_argument("--use-wandb", action="store_true")
    wandb.add_argument("--wandb-project", default="sbert-training")
    wandb.add_argument("--wandb-entity", default=None)
    wandb.add_argument("--wandb-run-name", default=None)
    wandb.add_argument("--wandb-tag", action="append", default=[])

    return parser


def _write_split(
    generator: MeshPairGenerator,
    path: Path,
    mode: str,
    bi_objective: str,
    positive_threshold: float,
    negative_threshold: float,
    batch_size: int,
) -> dict[str, int]:
    """Stream one generator split to JSONL in the format sbert_training accepts."""
    counts = {"generated": 0, "written": 0, "positive": 0, "negative": 0, "ambiguous": 0}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for batch in generator.iter_batches(batch_size):
            records: list[dict[str, Any]] = []
            for row in batch.iter_rows(named=True):
                counts["generated"] += 1
                record: dict[str, Any] = {
                    "sentence1": row["text1"],
                    "sentence2": row["text2"],
                    "score": float(row["score"]),
                }

                if mode == "bi-encoder":
                    score = record["score"]
                    if bi_objective in {"contrastive", "online-contrastive"}:
                        if score > positive_threshold:
                            record["label"] = 1.0
                            counts["positive"] += 1
                        elif score < negative_threshold:
                            record["label"] = 0.0
                            counts["negative"] += 1
                        else:
                            counts["ambiguous"] += 1
                            continue
                    elif bi_objective == "mnrl":
                        if score <= positive_threshold:
                            counts["ambiguous"] += 1
                            continue
                        counts["positive"] += 1
                    else:  # cosine similarity regression
                        record["label"] = score
                records.append(record)
                counts["written"] += 1
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(
        "%s: generated=%d written=%d positive=%d negative=%d skipped=%d -> %s",
        path.stem,
        counts["generated"],
        counts["written"],
        counts["positive"],
        counts["negative"],
        counts["ambiguous"],
        path,
    )
    return counts


def _trainer_command(args: argparse.Namespace, train_file: Path) -> list[str]:
    if not args.model_name:
        raise ValueError("--model-name is required unless --prepare-only is set")
    command = [sys.executable, str(Path(__file__).with_name("sbert_training.py"))]
    command.extend(["--seed", str(args.seed)])
    if args.use_wandb:
        command.extend(["--use-wandb", "--wandb-project", args.wandb_project])
        if args.wandb_entity:
            command.extend(["--wandb-entity", args.wandb_entity])
        if args.wandb_run_name:
            command.extend(["--wandb-run-name", args.wandb_run_name])
        for tag in args.wandb_tag:
            command.extend(["--wandb-tag", tag])

    command.extend(
        [
            args.mode,
            "--model-name",
            args.model_name,
            "--train-file",
            str(train_file),
            "--text-col-1",
            "sentence1",
            "--text-col-2",
            "sentence2",
            "--output-dir",
            args.output_dir,
            "--max-seq-length",
            str(args.max_seq_length),
            "--attn-implementation",
            args.attn_implementation,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size or (32 if args.mode == "bi-encoder" else 16)),
            "--learning-rate",
            str(args.learning_rate),
            "--warmup-ratio",
            str(args.warmup_ratio),
        ]
    )
    if args.use_amp:
        command.append("--use-amp")

    if args.mode == "bi-encoder":
        command.extend(["--objective", args.bi_objective])
        if args.bi_objective in {"contrastive", "online-contrastive", "cosine"}:
            command.extend(["--label-col", "label"])
        if args.validate_token_ids:
            command.append("--validate-token-ids")
        if args.with_bin_sampling:
            command.append("--with-bin-sampling")
        if args.no_save_every_epoch:
            command.append("--no-save-every-epoch")
    else:
        command.extend(["--label-col", "score", "--num-labels", "1"])
        if args.with_bin_sampling:
            command.append("--with-bin-sampling")
    return command


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parser().parse_args()

    if args.dev_fraction < 0 or args.test_fraction < 0 or args.dev_fraction + args.test_fraction >= 1:
        raise ValueError("--dev-fraction and --test-fraction must be >= 0 and sum to < 1.")
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if not 0 <= args.negative_threshold < args.positive_threshold <= 1:
        raise ValueError("Thresholds must satisfy 0 <= negative-threshold < positive-threshold <= 1.")
    if args.with_bin_sampling and args.mode == "bi-encoder" and args.bi_objective != "cosine":
        raise ValueError("--with-bin-sampling is only supported for bi-encoder cosine or cross-encoder training.")

    if args.mode == "bi-encoder" and args.bi_objective == "mnrl":
        logger.warning("MNRL treats all selected pairs as positives; low-score pairs are excluded.")

    df = load_documents(
        hf_dataset=args.hf_dataset,
        parquet_path=args.parquet_path,
        hf_split=args.hf_split,
        id_column=args.id_column,
        text_column=args.text_column,
        ids_column=args.ids_column,
    )

    data_dir = Path(args.data_dir) if args.data_dir else Path(args.output_dir).parent / f"{Path(args.output_dir).name}_mesh_pairs"
    data_dir.mkdir(parents=True, exist_ok=True)
    split_fractions = {
        "train": 1.0 - args.dev_fraction - args.test_fraction,
        "dev": args.dev_fraction,
        "test": args.test_fraction,
    }
    gen_kwargs = {
        "min_text_length": args.min_text_length,
        "min_ids": args.min_ids,
        "qualifier_mode": args.qualifier_mode,
        "exclude_ids": args.exclude_ids,
        "seed_num": args.seed_num,
        "pairs_per_seed": args.pairs_per_seed,
        "similarity": args.similarity,
        "tversky_alpha": args.tversky_alpha,
        "tversky_beta": args.tversky_beta,
        "idf_weighting": args.idf_weighting,
        "sampling": args.sampling,
        "n_bins": args.n_bins,
        "max_candidates": args.max_candidates,
        "num_random": args.num_random,
        "min_score": args.min_score,
        "max_score": args.max_score,
        "random_state": args.random_state,
    }
    generators, split_table = MeshPairGenerator.from_frame_splits(
        df,
        split_fractions=split_fractions,
        split_salt=args.split_salt,
        **gen_kwargs,
    )
    del df
    split_table.write_parquet(data_dir / "pmid_splits.parquet")

    train_file: Path | None = None
    train_counts: dict[str, int] | None = None
    for split_name in ["train", "dev", "test"]:
        generator = generators.pop(split_name, None)
        if generator is None:
            continue
        pair_path = data_dir / f"{split_name}.jsonl"
        counts = _write_split(
            generator,
            pair_path,
            mode=args.mode,
            bi_objective=args.bi_objective,
            positive_threshold=args.positive_threshold,
            negative_threshold=args.negative_threshold,
            batch_size=args.write_batch_size,
        )
        if split_name == "train":
            train_file = pair_path
            train_counts = counts
        del generator

    if train_file is None or train_counts is None:
        raise ValueError("No train split pair data was generated")
    if train_counts["written"] == 0:
        raise ValueError("No train examples remain after labeling/thresholding")
    if (
        args.mode == "bi-encoder"
        and args.bi_objective in {"contrastive", "online-contrastive"}
        and (train_counts["positive"] == 0 or train_counts["negative"] == 0)
    ):
        raise ValueError(
            "Contrastive objectives need at least one positive and one negative; "
            "adjust --positive-threshold / --negative-threshold or pair sampling."
        )
    if args.mode == "bi-encoder" and args.bi_objective == "mnrl" and train_counts["positive"] == 0:
        raise ValueError("No positive MNRL train examples; lower --positive-threshold.")
    if args.prepare_only:
        logger.info("Pair data prepared in %s; skipping training", data_dir)
        return

    command = _trainer_command(args, train_file)
    logger.info("Starting trainer: %s", " ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
