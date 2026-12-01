"""Simple SBERT training wrapper for bi-encoder and cross-encoder training.

References:
- https://www.sbert.net/docs/sentence_transformer/training_overview.html

This script intentionally keeps the interface minimal and data-format driven.

Examples
--------
Bi-encoder (MultipleNegativesRankingLoss):
    poetry run python scripts/sbert_training.py bi-encoder \
        --model-name sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
        --train-file /path/to/train_pairs.csv \
        --text-col-1 sentence1 \
        --text-col-2 sentence2 \
        --objective mnrl \
        --output-dir ./output/sbert-bi

Bi-encoder (CosineSimilarityLoss):
    poetry run python scripts/sbert_training.py bi-encoder \
        --model-name sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
        --train-file /path/to/train_pairs.csv \
        --text-col-1 sentence1 \
        --text-col-2 sentence2 \
        --label-col score \
        --objective cosine \
        --with-bin-sampling \
        --output-dir ./output/sbert-bi-cosine

Cross-encoder:
    poetry run python scripts/sbert_training.py cross-encoder \
        --model-name cross-encoder/ms-marco-MiniLM-L-6-v2 \
        --train-file /path/to/train_pairs.csv \
        --text-col-1 sentence1 \
        --text-col-2 sentence2 \
        --label-col label \
        --output-dir ./output/sbert-cross

Sparse-encoder:
    poetry run python scripts/sbert_training.py \
      --use-wandb \
      --wandb-project cardioner-sbert \
      --wandb-tag sparse --wandb-tag miriad --wandb-tag nl \
      sparse-encoder \
      --model-name CLTL/MedRoBERTa.nl \
      --hf-dataset UMCU/MIRIAD4.4.nl \
      --dataset-split train \
      --text-col-1 question \
      --text-col-2 answer \
      --objective smnrl \
      --max-seq-length 512 \
      --attn-implementation eager \
      --validate-token-ids \
      --epochs 1 \
      --batch-size 32 \
      --learning-rate 2e-5 \
      --output-dir ./output/medroberta-miriad-sparse

"""

from __future__ import annotations

import argparse
import inspect
import math
import os
import random
from functools import partial
from typing import Any, Callable, Iterable, Iterator, cast

import torch
import torch.nn as nn
from datasets import Dataset, load_dataset
from dotenv import load_dotenv
from sentence_transformers import InputExample, SentenceTransformer, losses, models
from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers.sampler import DefaultBatchSampler
from sentence_transformers.sparse_encoder import SparseEncoder
from sentence_transformers.sparse_encoder import losses as sparse_losses
from torch.utils.data import DataLoader


def _supports_kwarg(func: Callable[..., Any], kwarg: str) -> bool:
    return kwarg in inspect.signature(func).parameters


def _load_env_and_setup_hf_auth() -> tuple[str | None, str | None]:
    """Load .env and resolve Hugging Face token.

    Preference order:
    1) HF_TOKEN from env/.env (forced into HUGGINGFACE_HUB_TOKEN)
    2) Existing HUGGINGFACE_HUB_TOKEN

    Returns:
        (source_name, token_value)
    """
    load_dotenv()

    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        # Force precedence over potentially stale cached or exported hub tokens.
        os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_token
        return "HF_TOKEN", hf_token

    hub_token = os.getenv("HUGGINGFACE_HUB_TOKEN")
    if hub_token:
        return "HUGGINGFACE_HUB_TOKEN", hub_token

    return None, None


def _setup_wandb(
    args: argparse.Namespace,
    mode: str,
    config: dict[str, Any],
) -> tuple[Any | None, Callable[[float, int, int], None] | None]:
    if not args.use_wandb:
        return None, None

    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "Weights & Biases is not installed. Install it with 'poetry add wandb' or disable --use-wandb."
        ) from exc

    tags: list[str] | None = None
    if args.wandb_tags is not None:
        tags = []
        for item in args.wandb_tags:
            tags.extend([t for t in str(item).split(",") if t])

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        tags=tags,
        config=config,
    )

    def _wandb_callback(score: float, epoch: int, steps: int) -> None:
        wandb.log({"eval_score": score, "epoch": epoch, "steps": steps})

    wandb.log({"status": 1, "mode": mode})
    return run, _wandb_callback


def _trainer_logging_kwargs(
    args: argparse.Namespace,
    optimizer_steps_per_epoch: int,
    wandb_run: Any | None,
) -> dict[str, Any]:
    log_to_wandb = wandb_run is not None and args.wandb_loss_log_percent > 0
    should_log = args.print_loss_steps > 0 or log_to_wandb
    logging_steps = args.print_loss_steps or max(
        1,
        math.ceil(
            optimizer_steps_per_epoch * args.wandb_loss_log_percent / 100
        ),
    )
    return {
        "report_to": ["wandb"] if log_to_wandb else "none",
        "logging_strategy": "steps" if should_log else "no",
        "logging_steps": logging_steps,
    }


class _ConsoleLossLoggerWrapper(nn.Module):
    def __init__(self, loss_module: nn.Module, log_every_steps: int, mode: str):
        super().__init__()
        self.loss_module = loss_module
        self.log_every_steps = log_every_steps
        self.mode = mode
        self.global_step = 0

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        loss = self.loss_module(*args, **kwargs)
        self.global_step += 1
        if self.global_step % self.log_every_steps == 0:
            print(
                f"train/{self.mode}/loss step={self.global_step} "
                f"loss={float(loss.detach().item()):.6f}",
                flush=True,
            )
        return loss


class _WandbLossLoggerWrapper(nn.Module):
    def __init__(
        self,
        loss_module: nn.Module,
        wandb_run: Any,
        steps_per_epoch: int,
        log_every_percent: float,
        mode: str,
    ) -> None:
        super().__init__()
        self.loss_module = loss_module
        self.wandb_run = wandb_run
        self.steps_per_epoch = max(1, int(steps_per_epoch))
        self.mode = mode

        percent = max(float(log_every_percent), 0.0)
        self.log_interval_steps = max(1, math.ceil(self.steps_per_epoch * (percent / 100.0)))

        self.global_step = 0
        self.next_log_step_in_epoch = self.log_interval_steps

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        loss = self.loss_module(*args, **kwargs)

        self.global_step += 1
        step_in_epoch = ((self.global_step - 1) % self.steps_per_epoch) + 1
        epoch = ((self.global_step - 1) // self.steps_per_epoch) + 1

        should_log = step_in_epoch >= self.next_log_step_in_epoch or step_in_epoch == self.steps_per_epoch
        if should_log:
            try:
                loss_value = float(loss.detach().item())
            except Exception:
                loss_value = None

            payload: dict[str, Any] = {
                "train/global_step": self.global_step,
                "train/epoch": epoch,
                "train/step_in_epoch": step_in_epoch,
                "train/epoch_progress_pct": round((100.0 * step_in_epoch) / self.steps_per_epoch, 4),
                "mode": self.mode,
            }
            if loss_value is not None:
                payload["train/loss"] = loss_value

            self.wandb_run.log(payload)

            while self.next_log_step_in_epoch <= step_in_epoch:
                self.next_log_step_in_epoch += self.log_interval_steps

        if step_in_epoch == self.steps_per_epoch:
            self.next_log_step_in_epoch = self.log_interval_steps

        return loss


def _infer_data_format(path: str) -> tuple[str, dict]:
    ext = os.path.splitext(path)[1].lower()
    if ext in {".csv"}:
        return "csv", {}
    if ext in {".tsv"}:
        return "csv", {"delimiter": "\t"}
    if ext in {".json", ".jsonl"}:
        return "json", {}
    raise ValueError(
        f"Unsupported file extension '{ext}' for {path}. "
        "Use one of: .csv, .tsv, .json, .jsonl"
    )


def _load_single_split(path: str, hf_token: str | None = None) -> Dataset:
    dataset_format, kwargs = _infer_data_format(path)
    ds = load_dataset(dataset_format, data_files={"train": path}, token=hf_token, **kwargs)
    return ds["train"]


def _load_hf_split(
    dataset_name: str,
    split: str,
    subset: str | None = None,
    hf_token: str | None = None,
) -> Dataset:
    if subset:
        ds = load_dataset(dataset_name, subset, token=hf_token)
    else:
        ds = load_dataset(dataset_name, token=hf_token)

    if split not in ds:
        raise ValueError(f"Split '{split}' not found in dataset '{dataset_name}'. Available: {list(ds.keys())}")

    return ds[split]


def _validate_columns(dataset: Dataset, required_columns: Iterable[str], file_path: str) -> None:
    missing = [c for c in required_columns if c not in dataset.column_names]
    if missing:
        raise ValueError(
            f"Missing required columns in {file_path}: {missing}. "
            f"Available columns: {dataset.column_names}"
        )


def _to_float(label: object, col_name: str) -> float:
    try:
        return float(label)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Could not convert label from column '{col_name}' to float: {label!r}"
        ) from exc


def _build_bi_examples(
    dataset: Dataset,
    text_col_1: str,
    text_col_2: str,
    objective: str,
    label_col: str | None,
) -> list[InputExample]:
    examples: list[InputExample] = []

    for row in dataset:
        if row[text_col_1] is None or row[text_col_2] is None:
            continue

        s1 = str(row[text_col_1]).strip()
        s2 = str(row[text_col_2]).strip()
        if not s1 or not s2:
            continue

        if objective in {"cosine", "contrastive", "online-contrastive"}:
            if label_col is None:
                raise ValueError(f"--label-col is required when --objective={objective}")
            label = _to_float(row[label_col], label_col)
            if objective in {"contrastive", "online-contrastive"} and label not in (0.0, 1.0):
                raise ValueError(
                    f"{objective} labels must be 0 (negative) or 1 (positive), got {label!r}"
                )
            examples.append(InputExample(texts=[s1, s2], label=label))
        else:
            # For MultipleNegativesRankingLoss, labels are not used.
            examples.append(InputExample(texts=[s1, s2]))

    return examples


def _examples_to_dataset(examples: list[InputExample], include_labels: bool) -> Dataset:
    texts = [cast(list[str], example.texts) for example in examples]
    data: dict[str, Any] = {
        f"sentence_{index}": [row[index] for row in texts]
        for index in range(len(texts[0]))
    }
    if include_labels:
        data["label"] = [example.label for example in examples]
    return Dataset.from_dict(data)


def _build_cross_examples(
    dataset: Dataset,
    text_col_1: str,
    text_col_2: str,
    label_col: str,
) -> list[InputExample]:
    examples: list[InputExample] = []
    for row in dataset:
        if row[text_col_1] is None or row[text_col_2] is None:
            continue

        s1 = str(row[text_col_1]).strip()
        s2 = str(row[text_col_2]).strip()
        if not s1 or not s2:
            continue

        label = _to_float(row[label_col], label_col)
        examples.append(InputExample(texts=[s1, s2], label=label))
    return examples


class ScoreBinBatchSampler(DefaultBatchSampler):
    """Draw one example per occupied score bin in every batch, with replacement."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        drop_last: bool,
        valid_label_columns: list[str] | None = None,
        generator: torch.Generator | None = None,
        seed: int = 0,
        num_bins: int = 16,
    ) -> None:
        super().__init__(dataset, batch_size, drop_last, valid_label_columns, generator, seed)
        if num_bins < 1:
            raise ValueError("num_bins must be positive")
        self.num_bins = min(num_bins, batch_size)
        scores = [float(score) for score in dataset["label"]]
        if not scores:
            raise ValueError("Cannot sample score bins from an empty dataset")
        if not all(math.isfinite(score) for score in scores):
            raise ValueError("Score-bin sampling requires finite numeric labels")

        self.rng = random.Random(seed)
        self.buckets: list[list[int]] = [[] for _ in range(self.num_bins)]
        score_min = min(scores)
        score_max = max(scores)
        score_range = score_max - score_min
        for index, score in enumerate(scores):
            if score_range == 0:
                bin_index = 0
            else:
                bin_index = min(int((score - score_min) / score_range * self.num_bins), self.num_bins - 1)
            self.buckets[bin_index].append(index)

        self.buckets = [bucket for bucket in self.buckets if bucket]
        self.num_batches = math.ceil(len(scores) / batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.num_batches):
            batch = [self.rng.choice(bucket) for bucket in self.buckets]
            while len(batch) < self.batch_size:
                bucket = self.rng.choice(self.buckets)
                batch.append(self.rng.choice(bucket))
            self.rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.num_batches


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_model_vocab_size(st_model: SentenceTransformer) -> int | None:
    try:
        first_module = st_model[0]
        auto_model = getattr(first_module, "auto_model", None)
        config = getattr(auto_model, "config", None)
        vocab_size = getattr(config, "vocab_size", None)
        return int(vocab_size) if vocab_size is not None else None
    except Exception:
        return None


def _preflight_validate_token_ids(
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    max_seq_length: int,
    vocab_size: int,
    sample_size: int,
) -> None:
    if sample_size <= 0:
        return

    to_check = pairs[: min(sample_size, len(pairs))]
    for i, (a, b) in enumerate(to_check):
        encoded = tokenizer(
            a,
            b,
            truncation=True,
            max_length=max_seq_length,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        input_ids = encoded.get("input_ids", [])
        bad = [tid for tid in input_ids if tid < 0 or tid >= vocab_size]
        if bad:
            raise ValueError(
                "Token id out of bounds for model vocab during preflight check. "
                f"Example index={i}, max_seq_length={max_seq_length}, vocab_size={vocab_size}, "
                f"first_bad_token_id={bad[0]}. "
                "This typically indicates a tokenizer/model vocab mismatch."
            )


def _validate_data_source_args(args: argparse.Namespace) -> None:
    if args.hf_dataset is None and args.train_file is None:
        raise ValueError("Provide either --train-file or --hf-dataset")
    if args.hf_dataset is not None and args.train_file is not None:
        raise ValueError("Use only one data source: --train-file or --hf-dataset (not both)")


def _train_bi_encoder(args: argparse.Namespace, hf_token: str | None = None) -> None:
    _validate_data_source_args(args)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.with_bin_sampling and args.objective != "cosine":
        raise ValueError("--with-bin-sampling is only supported with --objective cosine for bi-encoders")
    if args.with_bin_sampling and args.score_n_bins < 1:
        raise ValueError("--score-n-bins must be positive")
    if args.hf_dataset is not None:
        train_ds = _load_hf_split(args.hf_dataset, args.dataset_split, args.hf_subset, hf_token=hf_token)
        source_name = f"hf://{args.hf_dataset}[{args.dataset_split}]"
    else:
        if args.train_file is None:
            raise ValueError("Provide either --train-file or --hf-dataset")
        train_ds = _load_single_split(args.train_file, hf_token=hf_token)
        source_name = args.train_file

    required = [args.text_col_1, args.text_col_2]
    if args.objective in {"cosine", "contrastive", "online-contrastive"}:
        if args.label_col is None:
            raise ValueError(f"--label-col is required for --objective={args.objective}")
        required.append(args.label_col)

    _validate_columns(train_ds, required, source_name)

    train_examples = _build_bi_examples(
        train_ds,
        text_col_1=args.text_col_1,
        text_col_2=args.text_col_2,
        objective=args.objective,
        label_col=args.label_col,
    )
    if not train_examples:
        raise ValueError("No valid training examples after filtering null/empty text pairs")

    model_kwargs: dict[str, Any] = {"attn_implementation": args.attn_implementation}
    model = SentenceTransformer(args.model_name, model_kwargs=model_kwargs, token=hf_token)
    model.max_seq_length = args.max_seq_length

    vocab_size = _get_model_vocab_size(model)
    if args.validate_token_ids and vocab_size is not None:
        pairs = [(ex.texts[0], ex.texts[1]) for ex in train_examples]
        _preflight_validate_token_ids(
            tokenizer=model.tokenizer,
            pairs=pairs,
            max_seq_length=args.max_seq_length,
            vocab_size=vocab_size,
            sample_size=args.token_check_samples,
        )

    if args.with_bin_sampling:
        print(
            f"Score-bin sampling enabled: each batch draws one example per occupied bin among "
            f"{min(args.score_n_bins, args.batch_size)} equal-width bins over the observed training-label range, "
            "then fills remaining slots from occupied bins with replacement."
        )

    if args.objective == "mnrl":
        train_loss = losses.MultipleNegativesRankingLoss(model)
    elif args.objective == "cosine":
        train_loss = losses.CosineSimilarityLoss(model)
    elif args.objective == "contrastive":
        train_loss = losses.ContrastiveLoss(model)
    elif args.objective == "online-contrastive":
        train_loss = losses.OnlineContrastiveLoss(model)
    else:
        raise ValueError(f"Unsupported objective: {args.objective}")

    steps_per_epoch = math.ceil(len(train_examples) / args.batch_size)
    warmup_steps = math.ceil(steps_per_epoch * args.epochs * args.warmup_ratio)
    checkpoint_path = os.path.join(args.output_dir, "checkpoints")

    wandb_config = {
        "mode": "bi-encoder",
        "model_name": args.model_name,
        "dataset_source": source_name,
        "dataset_rows": len(train_ds),
        "train_examples": len(train_examples),
        "objective": args.objective,
        "text_col_1": args.text_col_1,
        "text_col_2": args.text_col_2,
        "max_seq_length": args.max_seq_length,
        "label_col": args.label_col,
        "attn_implementation": args.attn_implementation,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "with_bin_sampling": args.with_bin_sampling,
        "score_n_bins": min(args.score_n_bins, args.batch_size),
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "warmup_steps": warmup_steps,
        "save_every_epoch": args.save_every_epoch,
        "checkpoint_path": checkpoint_path if args.save_every_epoch else None,
        "wandb_loss_log_percent": args.wandb_loss_log_percent,
        "use_amp": args.use_amp,
        "output_dir": args.output_dir,
    }
    wandb_run, wandb_callback = _setup_wandb(args, mode="bi-encoder", config=wandb_config)

    if args.with_bin_sampling or args.gradient_accumulation_steps > 1:
        from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments

        train_dataset = _examples_to_dataset(
            train_examples, include_labels=args.objective != "mnrl"
        )
        optimizer_steps_per_epoch = math.ceil(
            steps_per_epoch / args.gradient_accumulation_steps
        )
        trainer_kwargs = _trainer_logging_kwargs(
            args, optimizer_steps_per_epoch, wandb_run
        )
        if args.with_bin_sampling:
            trainer_kwargs["batch_sampler"] = partial(
                ScoreBinBatchSampler, num_bins=args.score_n_bins
            )
        trainer_args = SentenceTransformerTrainingArguments(
            output_dir=checkpoint_path if args.save_every_epoch else args.output_dir,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            warmup_steps=math.ceil(
                optimizer_steps_per_epoch * args.epochs * args.warmup_ratio
            ),
            weight_decay=0.01,
            fp16=args.use_amp,
            save_strategy="epoch" if args.save_every_epoch else "no",
            seed=args.seed,
            **trainer_kwargs,
        )
        trainer = SentenceTransformerTrainer(
            model=model, args=trainer_args, train_dataset=train_dataset, loss=train_loss
        )
        try:
            trainer.train()
            model.save(args.output_dir)
        finally:
            if wandb_run is not None:
                wandb_run.finish()
        return

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    if wandb_run is not None and args.wandb_loss_log_percent > 0:
        train_loss = _WandbLossLoggerWrapper(
            loss_module=train_loss,
            wandb_run=wandb_run,
            steps_per_epoch=steps_per_epoch,
            log_every_percent=args.wandb_loss_log_percent,
            mode="bi-encoder",
        )
    if args.print_loss_steps > 0:
        train_loss = _ConsoleLossLoggerWrapper(
            train_loss, args.print_loss_steps, mode="bi-encoder"
        )

    fit_kwargs: dict[str, Any] = {
        "train_objectives": [(train_dataloader, train_loss)],
        "epochs": args.epochs,
        "warmup_steps": warmup_steps,
        "optimizer_params": {"lr": args.learning_rate},
        "output_path": args.output_dir,
        "show_progress_bar": True,
        "use_amp": args.use_amp,
    }
    if args.save_every_epoch:
        fit_kwargs["checkpoint_path"] = checkpoint_path
        fit_kwargs["checkpoint_save_steps"] = steps_per_epoch
    if wandb_callback is not None:
        if _supports_kwarg(model.fit, "callback"):
            fit_kwargs["callback"] = wandb_callback
        else:
            print("Warning: SentenceTransformer.fit does not support 'callback'; W&B will only log run config.")

    try:
        model.fit(**fit_kwargs)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


class _EmbeddingRegressionLoss(nn.Module):
    """Compare a single-text embedding with its dense target vector."""

    def __init__(self, model: SentenceTransformer, objective: str = "cosine"):
        super().__init__()
        self.model = model
        self.objective = objective

    def forward(self, sentence_features: list[dict[str, torch.Tensor]], labels: torch.Tensor) -> torch.Tensor:
        predicted = self.model(sentence_features[0])["sentence_embedding"]
        targets = labels.to(device=predicted.device, dtype=predicted.dtype)
        if targets.shape != predicted.shape:
            raise ValueError(
                f"Target vectors have shape {tuple(targets.shape)}, encoder outputs have shape {tuple(predicted.shape)}"
            )
        if self.objective == "cosine":
            return 1.0 - torch.nn.functional.cosine_similarity(
                predicted, targets, dim=-1
            ).mean()
        return torch.nn.functional.mse_loss(predicted, targets)


def _build_embedding_regression_examples(
    dataset: Any,
    text_col: str,
    target_col: str,
) -> tuple[list[InputExample], int]:
    examples: list[InputExample] = []
    target_dimension: int | None = None
    for row in dataset:
        if row[text_col] is None or row[target_col] is None:
            continue
        text = str(row[text_col]).strip()
        if not text:
            continue
        try:
            target = [float(value) for value in row[target_col]]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid target vector in column '{target_col}': {row[target_col]!r}") from exc
        if not target or not all(math.isfinite(value) for value in target):
            raise ValueError("Embedding regression targets must be non-empty finite vectors")
        if target_dimension is None:
            target_dimension = len(target)
        elif len(target) != target_dimension:
            raise ValueError(
                f"Inconsistent target vector dimensions: expected {target_dimension}, got {len(target)}"
            )
        examples.append(InputExample(texts=[text], label=cast(Any, target)))
    if target_dimension is None:
        raise ValueError("No valid embedding-regression examples in the training file")
    return examples, target_dimension


def _train_embedding_regression(args: argparse.Namespace, hf_token: str | None = None) -> None:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if not args.train_file:
        raise ValueError("--train-file is required for embedding-regression")

    train_ds = _load_single_split(args.train_file, hf_token=hf_token)
    _validate_columns(train_ds, [args.text_col, args.target_col], args.train_file)
    train_examples, target_dimension = _build_embedding_regression_examples(
        train_ds, args.text_col, args.target_col
    )

    model = SentenceTransformer(
        args.model_name,
        model_kwargs={"attn_implementation": args.attn_implementation},
        token=hf_token,
    )
    model.max_seq_length = args.max_seq_length
    source_dimension = model.get_sentence_embedding_dimension()
    if source_dimension is None:
        raise ValueError("Could not determine the encoder's sentence embedding dimension")
    projection_activation = (
        nn.Tanh() if args.projection_activation == "tanh" else nn.Identity()
    )
    model.add_module(
        "target_projection",
        models.Dense(
            in_features=source_dimension,
            out_features=target_dimension,
            activation_function=projection_activation,
        ),
    )
    print(
        f"Added {args.projection_activation} projection: "
        f"{source_dimension} -> {target_dimension} dimensions"
    )

    if args.validate_token_ids:
        vocab_size = _get_model_vocab_size(model)
        if vocab_size is not None:
            _preflight_validate_token_ids(
                tokenizer=model.tokenizer,
                pairs=[
                    (cast(list[str], example.texts)[0], cast(list[str], example.texts)[0])
                    for example in train_examples
                ],
                max_seq_length=args.max_seq_length,
                vocab_size=vocab_size,
                sample_size=args.token_check_samples,
            )

    train_loss = _EmbeddingRegressionLoss(model, objective=args.embedding_loss)
    train_dataloader = DataLoader(cast(Any, train_examples), shuffle=True, batch_size=args.batch_size)
    steps_per_epoch = math.ceil(len(train_examples) / args.batch_size)
    warmup_steps = math.ceil(steps_per_epoch * args.epochs * args.warmup_ratio)
    checkpoint_path = os.path.join(args.output_dir, "checkpoints")
    wandb_config = {
        "mode": "embedding-regression",
        "model_name": args.model_name,
        "dataset_source": args.train_file,
        "train_examples": len(train_examples),
        "target_dimension": target_dimension,
        "projection_activation": args.projection_activation,
        "objective": args.embedding_loss,
        "text_col": args.text_col,
        "target_col": args.target_col,
        "max_seq_length": args.max_seq_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "use_amp": args.use_amp,
        "output_dir": args.output_dir,
    }
    wandb_run, wandb_callback = _setup_wandb(
        args, mode="embedding-regression", config=wandb_config
    )
    if args.gradient_accumulation_steps > 1:
        from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments

        train_dataset = _examples_to_dataset(train_examples, include_labels=True)
        optimizer_steps_per_epoch = math.ceil(
            steps_per_epoch / args.gradient_accumulation_steps
        )
        logging_kwargs = _trainer_logging_kwargs(
            args, optimizer_steps_per_epoch, wandb_run
        )
        trainer_args = SentenceTransformerTrainingArguments(
            output_dir=checkpoint_path if args.save_every_epoch else args.output_dir,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            warmup_steps=math.ceil(
                optimizer_steps_per_epoch * args.epochs * args.warmup_ratio
            ),
            weight_decay=0.01,
            fp16=args.use_amp,
            save_strategy="epoch" if args.save_every_epoch else "no",
            seed=args.seed,
            **logging_kwargs,
        )
        trainer = SentenceTransformerTrainer(
            model=model, args=trainer_args, train_dataset=train_dataset, loss=train_loss
        )
        try:
            trainer.train()
            model.save(args.output_dir)
        finally:
            if wandb_run is not None:
                wandb_run.finish()
        return

    if wandb_run is not None and args.wandb_loss_log_percent > 0:
        train_loss = _WandbLossLoggerWrapper(
            loss_module=train_loss,
            wandb_run=wandb_run,
            steps_per_epoch=steps_per_epoch,
            log_every_percent=args.wandb_loss_log_percent,
            mode="embedding-regression",
        )
    if args.print_loss_steps > 0:
        train_loss = _ConsoleLossLoggerWrapper(
            train_loss, args.print_loss_steps, mode="embedding-regression"
        )

    fit_kwargs: dict[str, Any] = {
        "train_objectives": [(train_dataloader, train_loss)],
        "epochs": args.epochs,
        "warmup_steps": warmup_steps,
        "optimizer_params": {"lr": args.learning_rate},
        "output_path": args.output_dir,
        "show_progress_bar": True,
        "use_amp": args.use_amp,
    }
    if args.save_every_epoch:
        fit_kwargs["checkpoint_path"] = checkpoint_path
        fit_kwargs["checkpoint_save_steps"] = steps_per_epoch
    if wandb_callback is not None:
        if _supports_kwarg(model.fit, "callback"):
            fit_kwargs["callback"] = wandb_callback
        else:
            print("Warning: SentenceTransformer.fit does not support 'callback'; W&B will only log run config.")
    try:
        model.fit(**fit_kwargs)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


def _train_sparse_encoder(args: argparse.Namespace, hf_token: str | None = None) -> None:
    _validate_data_source_args(args)

    if args.hf_dataset is not None:
        train_ds = _load_hf_split(args.hf_dataset, args.dataset_split, args.hf_subset, hf_token=hf_token)
        source_name = f"hf://{args.hf_dataset}[{args.dataset_split}]"
    else:
        if args.train_file is None:
            raise ValueError("Provide either --train-file or --hf-dataset")
        train_ds = _load_single_split(args.train_file, hf_token=hf_token)
        source_name = args.train_file

    required = [args.text_col_1, args.text_col_2]
    if args.objective in {"cosine", "contrastive"}:
        if args.label_col is None:
            raise ValueError(f"--label-col is required for --objective={args.objective}")
        required.append(args.label_col)

    _validate_columns(train_ds, required, source_name)

    train_examples = _build_bi_examples(
        train_ds,
        text_col_1=args.text_col_1,
        text_col_2=args.text_col_2,
        objective=args.objective,
        label_col=args.label_col,
    )
    if not train_examples:
        raise ValueError("No valid training examples after filtering null/empty text pairs")

    model_kwargs: dict[str, Any] = {"attn_implementation": args.attn_implementation}
    model = SparseEncoder(args.model_name, model_kwargs=model_kwargs, token=hf_token)
    model.max_seq_length = args.max_seq_length

    vocab_size = _get_model_vocab_size(model)
    if args.validate_token_ids and vocab_size is not None:
        pairs = [(ex.texts[0], ex.texts[1]) for ex in train_examples]
        _preflight_validate_token_ids(
            tokenizer=model.tokenizer,
            pairs=pairs,
            max_seq_length=args.max_seq_length,
            vocab_size=vocab_size,
            sample_size=args.token_check_samples,
        )

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)

    if args.objective == "smnrl":
        base_loss = sparse_losses.SparseMultipleNegativesRankingLoss(model)
        train_loss = sparse_losses.SpladeLoss(
            model=model,
            loss=base_loss,
            document_regularizer_weight=args.splade_doc_reg_weight,
            query_regularizer_weight=args.splade_query_reg_weight,
        )
    elif args.objective == "cosine":
        train_loss = sparse_losses.SparseCosineSimilarityLoss(model)
    else:
        raise ValueError(f"Unsupported objective: {args.objective}")

    steps_per_epoch = len(train_dataloader)
    warmup_steps = math.ceil(steps_per_epoch * args.epochs * args.warmup_ratio)
    checkpoint_path = os.path.join(args.output_dir, "checkpoints")

    wandb_config = {
        "mode": "sparse-encoder",
        "model_name": args.model_name,
        "dataset_source": source_name,
        "dataset_rows": len(train_ds),
        "train_examples": len(train_examples),
        "objective": args.objective,
        "text_col_1": args.text_col_1,
        "text_col_2": args.text_col_2,
        "max_seq_length": args.max_seq_length,
        "label_col": args.label_col,
        "splade_doc_reg_weight": args.splade_doc_reg_weight,
        "splade_query_reg_weight": args.splade_query_reg_weight,
        "attn_implementation": args.attn_implementation,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "warmup_steps": warmup_steps,
        "save_every_epoch": args.save_every_epoch,
        "checkpoint_path": checkpoint_path if args.save_every_epoch else None,
        "wandb_loss_log_percent": args.wandb_loss_log_percent,
        "use_amp": args.use_amp,
        "output_dir": args.output_dir,
    }
    wandb_run, wandb_callback = _setup_wandb(args, mode="sparse-encoder", config=wandb_config)

    if args.gradient_accumulation_steps > 1:
        from sentence_transformers.sparse_encoder import (
            SparseEncoderTrainer,
            SparseEncoderTrainingArguments,
        )

        train_dataset = _examples_to_dataset(
            train_examples, include_labels=args.objective == "cosine"
        )
        optimizer_steps_per_epoch = math.ceil(
            steps_per_epoch / args.gradient_accumulation_steps
        )
        logging_kwargs = _trainer_logging_kwargs(
            args, optimizer_steps_per_epoch, wandb_run
        )
        trainer_args = SparseEncoderTrainingArguments(
            output_dir=checkpoint_path if args.save_every_epoch else args.output_dir,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            warmup_steps=math.ceil(
                optimizer_steps_per_epoch * args.epochs * args.warmup_ratio
            ),
            weight_decay=0.01,
            fp16=args.use_amp,
            save_strategy="epoch" if args.save_every_epoch else "no",
            seed=args.seed,
            **logging_kwargs,
        )
        trainer = SparseEncoderTrainer(
            model=model, args=trainer_args, train_dataset=train_dataset, loss=train_loss
        )
        try:
            trainer.train()
            model.save(args.output_dir)
        finally:
            if wandb_run is not None:
                wandb_run.finish()
        return

    if wandb_run is not None and args.wandb_loss_log_percent > 0:
        train_loss = _WandbLossLoggerWrapper(
            loss_module=train_loss,
            wandb_run=wandb_run,
            steps_per_epoch=steps_per_epoch,
            log_every_percent=args.wandb_loss_log_percent,
            mode="sparse-encoder",
        )
    if args.print_loss_steps > 0:
        train_loss = _ConsoleLossLoggerWrapper(
            train_loss, args.print_loss_steps, mode="sparse-encoder"
        )

    fit_kwargs: dict[str, Any] = {
        "train_objectives": [(train_dataloader, train_loss)],
        "epochs": args.epochs,
        "warmup_steps": warmup_steps,
        "optimizer_params": {"lr": args.learning_rate},
        "output_path": args.output_dir,
        "show_progress_bar": True,
        "use_amp": args.use_amp,
    }
    if args.save_every_epoch:
        fit_kwargs["checkpoint_path"] = checkpoint_path
        fit_kwargs["checkpoint_save_steps"] = steps_per_epoch

    if wandb_callback is not None:
        if _supports_kwarg(model.fit, "callback"):
            fit_kwargs["callback"] = wandb_callback
        else:
            print("Warning: SparseEncoder.fit does not support 'callback'; W&B will only log run config.")

    try:
        model.fit(**fit_kwargs)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


def _train_cross_encoder(args: argparse.Namespace, hf_token: str | None = None) -> None:
    _validate_data_source_args(args)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.with_bin_sampling and args.score_n_bins < 1:
        raise ValueError("--score-n-bins must be positive")

    if args.hf_dataset is not None:
        train_ds = _load_hf_split(args.hf_dataset, args.dataset_split, args.hf_subset, hf_token=hf_token)
        source_name = f"hf://{args.hf_dataset}[{args.dataset_split}]"
    else:
        if args.train_file is None:
            raise ValueError("Provide either --train-file or --hf-dataset")
        train_ds = _load_single_split(args.train_file, hf_token=hf_token)
        source_name = args.train_file

    required = [args.text_col_1, args.text_col_2, args.label_col]
    _validate_columns(train_ds, required, source_name)

    train_examples = _build_cross_examples(
        train_ds,
        text_col_1=args.text_col_1,
        text_col_2=args.text_col_2,
        label_col=args.label_col,
    )
    if not train_examples:
        raise ValueError("No valid training examples after filtering null/empty text pairs")

    if args.with_bin_sampling:
        print(
            f"Score-bin sampling enabled: each batch draws one example per occupied bin among "
            f"{min(args.score_n_bins, args.batch_size)} equal-width bins over the observed training-label range, "
            "then fills remaining slots from occupied bins with replacement."
        )

    model = CrossEncoder(
        args.model_name,
        num_labels=args.num_labels,
        max_length=args.max_seq_length,
        model_kwargs={"attn_implementation": args.attn_implementation},
        token=hf_token,
    )

    steps_per_epoch = math.ceil(len(train_examples) / args.batch_size)
    warmup_steps = math.ceil(steps_per_epoch * args.epochs * args.warmup_ratio)

    wandb_config = {
        "mode": "cross-encoder",
        "model_name": args.model_name,
        "dataset_source": source_name,
        "dataset_rows": len(train_ds),
        "train_examples": len(train_examples),
        "text_col_1": args.text_col_1,
        "text_col_2": args.text_col_2,
        "label_col": args.label_col,
        "num_labels": args.num_labels,
        "max_seq_length": args.max_seq_length,
        "attn_implementation": args.attn_implementation,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "with_bin_sampling": args.with_bin_sampling,
        "score_n_bins": min(args.score_n_bins, args.batch_size),
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "warmup_steps": warmup_steps,
        "wandb_loss_log_percent": args.wandb_loss_log_percent,
        "use_amp": args.use_amp,
        "output_dir": args.output_dir,
    }
    wandb_run, wandb_callback = _setup_wandb(args, mode="cross-encoder", config=wandb_config)

    if args.with_bin_sampling or args.gradient_accumulation_steps > 1:
        from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments

        train_dataset = _examples_to_dataset(train_examples, include_labels=True)
        optimizer_steps_per_epoch = math.ceil(
            steps_per_epoch / args.gradient_accumulation_steps
        )
        trainer_kwargs = _trainer_logging_kwargs(
            args, optimizer_steps_per_epoch, wandb_run
        )
        if args.with_bin_sampling:
            trainer_kwargs["batch_sampler"] = partial(
                ScoreBinBatchSampler, num_bins=args.score_n_bins
            )
        trainer_args = CrossEncoderTrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            warmup_steps=math.ceil(
                optimizer_steps_per_epoch * args.epochs * args.warmup_ratio
            ),
            weight_decay=0.01,
            fp16=args.use_amp,
            save_strategy="no",
            seed=args.seed,
            **trainer_kwargs,
        )
        trainer = CrossEncoderTrainer(model=model, args=trainer_args, train_dataset=train_dataset)
        try:
            trainer.train()
            model.save(args.output_dir)
        finally:
            if wandb_run is not None:
                wandb_run.finish()
        return

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    fit_kwargs: dict[str, Any] = {
        "train_dataloader": train_dataloader,
        "epochs": args.epochs,
        "warmup_steps": warmup_steps,
        "optimizer_params": {"lr": args.learning_rate},
        "output_path": args.output_dir,
        "show_progress_bar": True,
        "use_amp": args.use_amp,
    }
    should_track_loss = args.print_loss_steps > 0 or (
        wandb_run is not None and args.wandb_loss_log_percent > 0
    )
    if should_track_loss:
        if args.num_labels == 1:
            loss_fct: nn.Module = nn.BCEWithLogitsLoss()
        else:
            loss_fct = nn.CrossEntropyLoss()
        if wandb_run is not None and args.wandb_loss_log_percent > 0:
            loss_fct = _WandbLossLoggerWrapper(
                loss_module=loss_fct,
                wandb_run=wandb_run,
                steps_per_epoch=len(train_dataloader),
                log_every_percent=args.wandb_loss_log_percent,
                mode="cross-encoder",
            )
        if args.print_loss_steps > 0:
            loss_fct = _ConsoleLossLoggerWrapper(
                loss_fct, args.print_loss_steps, mode="cross-encoder"
            )
        fit_kwargs["loss_fct"] = loss_fct

    if wandb_callback is not None:
        if _supports_kwarg(model.fit, "callback"):
            fit_kwargs["callback"] = wandb_callback
        else:
            print("Warning: CrossEncoder.fit does not support 'callback'; W&B will only log run config.")

    try:
        model.fit(**fit_kwargs)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simple SBERT training wrapper")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--use-wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", default="sbert-training", help="W&B project name")
    parser.add_argument("--wandb-entity", default=None, help="W&B entity/team (optional)")
    parser.add_argument("--wandb-run-name", default=None, help="W&B run name (optional)")
    parser.add_argument(
        "--wandb-tag",
        dest="wandb_tags",
        action="append",
        default=None,
        help="W&B tag (repeatable). You can also pass comma-separated values.",
    )
    parser.add_argument(
        "--wandb-loss-log-percent",
        type=float,
        default=10.0,
        help="Log training loss to W&B every X%% of an epoch (default: 10)",
    )

    subparsers = parser.add_subparsers(dest="mode", required=True)

    # Bi-encoder
    bi = subparsers.add_parser("bi-encoder", help="Train a bi-encoder model")
    bi.add_argument("--model-name", required=True, help="Hugging Face model name or local path")
    bi.add_argument("--train-file", default=None, help="Training file (.csv/.tsv/.json/.jsonl)")
    bi.add_argument("--hf-dataset", default=None, help="Hugging Face dataset name, e.g. UMCU/MIRIAD4.4.nl")
    bi.add_argument("--hf-subset", default=None, help="Optional dataset subset/config name")
    bi.add_argument("--dataset-split", default="train", help="Dataset split to use (default: train)")
    bi.add_argument("--text-col-1", default="sentence1", help="First text column")
    bi.add_argument("--text-col-2", default="sentence2", help="Second text column")
    bi.add_argument(
        "--objective",
        choices=["mnrl", "cosine", "contrastive", "online-contrastive"],
        default="mnrl",
        help=(
            "Training objective: mnrl (no labels), cosine (continuous score), "
            "or contrastive/online-contrastive (binary 0/1 labels)"
        ),
    )
    bi.add_argument(
        "--label-col",
        default=None,
        help="Label column (required for cosine and contrastive objectives)",
    )
    bi.add_argument("--output-dir", required=True, help="Output directory for saved model")
    bi.add_argument("--max-seq-length", type=int, default=512, help="Max sequence length")
    bi.add_argument(
        "--attn-implementation",
        choices=["eager", "sdpa", "flash_attention_2"],
        default="eager",
        help="Attention backend passed to Transformers AutoModel",
    )
    bi.add_argument(
        "--validate-token-ids",
        action="store_true",
        help="Preflight check token IDs are within model vocab bounds",
    )
    bi.add_argument(
        "--token-check-samples",
        type=int,
        default=5000,
        help="How many examples to scan during token-id preflight when enabled",
    )
    bi.add_argument(
        "--save-every-epoch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save bi-encoder checkpoint at every epoch boundary (default: true)",
    )
    bi.add_argument("--epochs", type=int, default=1)
    bi.add_argument("--batch-size", type=int, default=32)
    bi.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Microbatches per optimizer update; effective batch is batch-size times this value",
    )
    bi.add_argument(
        "--print-loss-steps",
        type=int,
        default=0,
        help="Print loss every N optimizer steps; 0 disables local loss printing",
    )
    bi.add_argument(
        "--with-bin-sampling",
        action="store_true",
        help="For cosine only: balance each batch across score bins",
    )
    bi.add_argument(
        "--score-n-bins",
        type=int,
        default=16,
        help="Number of equal-width score bins for --with-bin-sampling (capped at batch size)",
    )
    bi.add_argument("--learning-rate", type=float, default=2e-5)
    bi.add_argument("--warmup-ratio", type=float, default=0.1)
    bi.add_argument("--use-amp", action="store_true", help="Enable mixed precision")

    # Document embedding regression
    embedding = subparsers.add_parser(
        "embedding-regression",
        help="Regress a document encoder output to a dense target embedding vector",
    )
    embedding.add_argument("--model-name", required=True, help="Hugging Face model name or local path")
    embedding.add_argument("--train-file", required=True, help="JSON/JSONL file with text and target vector columns")
    embedding.add_argument("--text-col", default="text", help="Document text column")
    embedding.add_argument("--target-col", default="target_embedding", help="Dense target vector column")
    embedding.add_argument(
        "--projection-activation",
        choices=["tanh", "identity"],
        default="tanh",
        help="Projection activation; identity gives a linear projection",
    )
    embedding.add_argument(
        "--embedding-loss",
        choices=["cosine", "mse"],
        default="cosine",
        help="Vector regression loss (cosine distance by default; MSE is available for comparison)",
    )
    embedding.add_argument("--output-dir", required=True, help="Output directory for saved model")
    embedding.add_argument("--max-seq-length", type=int, default=512)
    embedding.add_argument(
        "--attn-implementation",
        choices=["eager", "sdpa", "flash_attention_2"],
        default="eager",
    )
    embedding.add_argument("--validate-token-ids", action="store_true")
    embedding.add_argument("--token-check-samples", type=int, default=5000)
    embedding.add_argument(
        "--save-every-epoch",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    embedding.add_argument("--epochs", type=int, default=1)
    embedding.add_argument("--batch-size", type=int, default=32)
    embedding.add_argument("--gradient-accumulation-steps", type=int, default=1)
    embedding.add_argument("--print-loss-steps", type=int, default=0)
    embedding.add_argument("--learning-rate", type=float, default=2e-5)
    embedding.add_argument("--warmup-ratio", type=float, default=0.1)
    embedding.add_argument("--use-amp", action="store_true")

    # Sparse-encoder
    sparse = subparsers.add_parser("sparse-encoder", help="Train a sparse encoder model")
    sparse.add_argument("--model-name", required=True, help="Hugging Face model name or local path")
    sparse.add_argument("--train-file", default=None, help="Training file (.csv/.tsv/.json/.jsonl)")
    sparse.add_argument("--hf-dataset", default=None, help="Hugging Face dataset name")
    sparse.add_argument("--hf-subset", default=None, help="Optional dataset subset/config name")
    sparse.add_argument("--dataset-split", default="train", help="Dataset split to use (default: train)")
    sparse.add_argument("--text-col-1", default="sentence1", help="First text column (query)")
    sparse.add_argument("--text-col-2", default="sentence2", help="Second text column (document)")
    sparse.add_argument(
        "--objective",
        choices=["smnrl", "cosine", "mnrl"],
        default="smnrl",
        help="Training objective: smnrl (wrapped with SpladeLoss; no label needed) or cosine (requires label)",
    )
    sparse.add_argument("--label-col", default=None, help="Label column (required for cosine objective)")
    sparse.add_argument(
        "--splade-doc-reg-weight",
        type=float,
        default=3e-5,
        help="Document regularizer weight used when --objective=smnrl",
    )
    sparse.add_argument(
        "--splade-query-reg-weight",
        type=float,
        default=1e-5,
        help="Query regularizer weight used when --objective=smnrl",
    )
    sparse.add_argument("--output-dir", required=True, help="Output directory for saved model")
    sparse.add_argument("--max-seq-length", type=int, default=512, help="Max sequence length")
    sparse.add_argument(
        "--attn-implementation",
        choices=["eager", "sdpa", "flash_attention_2"],
        default="eager",
        help="Attention backend passed to Transformers AutoModel",
    )
    sparse.add_argument(
        "--validate-token-ids",
        action="store_true",
        help="Preflight check token IDs are within model vocab bounds",
    )
    sparse.add_argument(
        "--token-check-samples",
        type=int,
        default=5000,
        help="How many examples to scan during token-id preflight when enabled",
    )
    sparse.add_argument(
        "--save-every-epoch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save sparse encoder checkpoint at every epoch boundary (default: true)",
    )
    sparse.add_argument("--epochs", type=int, default=1)
    sparse.add_argument("--batch-size", type=int, default=8)
    sparse.add_argument("--gradient-accumulation-steps", type=int, default=1)
    sparse.add_argument("--print-loss-steps", type=int, default=0)
    sparse.add_argument("--learning-rate", type=float, default=2e-5)
    sparse.add_argument("--warmup-ratio", type=float, default=0.1)
    sparse.add_argument("--use-amp", action="store_true", help="Enable mixed precision")

    # Cross-encoder
    cross = subparsers.add_parser("cross-encoder", help="Train a cross-encoder model")
    cross.add_argument("--model-name", required=True, help="Hugging Face model name or local path")
    cross.add_argument("--train-file", default=None, help="Training file (.csv/.tsv/.json/.jsonl)")
    cross.add_argument("--hf-dataset", default=None, help="Hugging Face dataset name")
    cross.add_argument("--hf-subset", default=None, help="Optional dataset subset/config name")
    cross.add_argument("--dataset-split", default="train", help="Dataset split to use (default: train)")
    cross.add_argument("--text-col-1", default="sentence1", help="First text column")
    cross.add_argument("--text-col-2", default="sentence2", help="Second text column")
    cross.add_argument("--label-col", default="label", help="Numeric label column")
    cross.add_argument("--num-labels", type=int, default=1, help="Number of output labels")
    cross.add_argument("--max-seq-length", type=int, default=512, help="Max sequence length")
    cross.add_argument(
        "--attn-implementation",
        choices=["eager", "sdpa", "flash_attention_2"],
        default="eager",
        help="Attention backend passed to Transformers AutoModel",
    )
    cross.add_argument("--output-dir", required=True, help="Output directory for saved model")
    cross.add_argument("--epochs", type=int, default=1)
    cross.add_argument("--batch-size", type=int, default=16)
    cross.add_argument("--gradient-accumulation-steps", type=int, default=1)
    cross.add_argument("--print-loss-steps", type=int, default=0)
    cross.add_argument(
        "--with-bin-sampling",
        action="store_true",
        help="Balance each cross-encoder batch across score bins",
    )
    cross.add_argument(
        "--score-n-bins",
        type=int,
        default=16,
        help="Number of equal-width score bins for --with-bin-sampling (capped at batch size)",
    )
    cross.add_argument("--learning-rate", type=float, default=2e-5)
    cross.add_argument("--warmup-ratio", type=float, default=0.1)
    cross.add_argument("--use-amp", action="store_true", help="Enable mixed precision")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    token_source, hf_token = _load_env_and_setup_hf_auth()
    if token_source is not None:
        print(f"Using Hugging Face auth token from {token_source} for dataset/model downloads.")
    else:
        print("No HF token found in env/.env. Will rely on public access or local cached credentials.")

    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient-accumulation-steps must be at least 1")
    if args.print_loss_steps < 0:
        raise ValueError("--print-loss-steps must be non-negative")

    _set_seed(args.seed)

    if args.mode == "bi-encoder":
        _train_bi_encoder(args, hf_token=hf_token)
    elif args.mode == "embedding-regression":
        _train_embedding_regression(args, hf_token=hf_token)
    elif args.mode == "sparse-encoder":
        _train_sparse_encoder(args, hf_token=hf_token)
    elif args.mode == "cross-encoder":
        _train_cross_encoder(args, hf_token=hf_token)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
