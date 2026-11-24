Training scripts for:

* [x] sap pretraining
* [x] mirrorBERT pretraining
* [x] Hugging Face NER training (`run_hf_ai4privacy_training.sh`)
* [ ] KRISSBERT pretraining
* [x] cross-encoder pretraining (`sbert_training.py`)
* [x] sparse-encoder pretraining (`sbert_training.py`)
* [ ] hyperbolic embedder based on SNOMED-CT/UMLS graph

## Simple SBERT wrapper

Use `scripts/sbert_training.py` for quick SentenceTransformers training.

### Bi-encoder

Supported objectives:
- `mnrl`: `MultipleNegativesRankingLoss` (only sentence pairs)
- `cosine`: `CosineSimilarityLoss` (sentence pairs + numeric similarity score)

For cosine score regression, add `--with-bin-sampling` to balance score ranges in every batch. Control the number of equal-width training bins with `--score-n-bins` (default: 16; capped at batch size). Each batch draws once from every occupied bin and fills any remaining slots from occupied bins with replacement. Continuous score labels are unchanged. This option is also available for cross-encoder training. In `train_mesh_similarity.py`, `--n-bins` remains the separate pair-generation setting.

### MeSH document embedding regression

`train_mesh_similarity.py embedding-regression` creates one target vector per document by averaging static embeddings for its MeSH descriptors, then trains a single-text encoder with vector MSE loss. The prepared JSONL rows contain `sample_id` (the source PMID), `text`, and `target_embedding`.

This mode reads human-readable MeSH terms from `meta_mesh_terms` (override with `--terms-column`). Target generation is a separate preprocessing stage and can run on a GPU; encoder training can then run later without loading the target embedder:

```bash
# Stage 1: prepare target vectors using the target embedder on GPU
poetry run python scripts/train_mesh_similarity.py embedding-regression --prepare-only \\
  --target-embedder-name sentence-transformers/static-retrieval-mrl-en-v1 \\
  --target-device cuda \\
  --data-dir output/mesh-targets \\
  --output-dir output/mesh-embedding-regression

# Stage 2: train using the saved vectors; --data-dir must point to Stage 1
poetry run python scripts/train_mesh_similarity.py embedding-regression --train-only \\
  --data-dir output/mesh-targets \\
  --model-name UMCU/MedRoBERTa.nl \\
  --output-dir output/mesh-embedding-regression
```

The trained SentenceTransformer gets a linear projection layer automatically if its output size differs from the target vector dimension. `--min-ids` defaults to 1 for this mode.

Example (`mnrl`):

```bash
poetry run python scripts/sbert_training.py bi-encoder \
  --model-name sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  --train-file /path/to/train.csv \
  --text-col-1 sentence1 \
  --text-col-2 sentence2 \
  --objective mnrl \
  --max-seq-length 512 \
  --output-dir ./output/sbert-bi
```

### Sparse-encoder

Example (`SparseMultipleNegativesRankingLoss` wrapped in `SpladeLoss`):

```bash
poetry run python scripts/sbert_training.py sparse-encoder \
  --model-name CLTL/MedRoBERTa.nl \
  --hf-dataset UMCU/MIRIAD4.4.nl \
  --dataset-split train \
  --text-col-1 question \
  --text-col-2 answer \
  --objective smnrl \
  --splade-doc-reg-weight 3e-5 \
  --splade-query-reg-weight 1e-5 \
  --max-seq-length 512 \
  --attn-implementation eager \
  --output-dir ./output/medroberta-miriad-sparse
```

### Cross-encoder

Example:

```bash
poetry run python scripts/sbert_training.py cross-encoder \
  --model-name cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --train-file /path/to/train.csv \
  --text-col-1 sentence1 \
  --text-col-2 sentence2 \
  --label-col label \
  --output-dir ./output/sbert-cross
```

Input files can be `.csv`, `.tsv`, `.json`, or `.jsonl` and must contain the selected column names.

For score regression, add `--with-bin-sampling` to balance score ranges within cross-encoder batches. It divides the observed training-label range into as many equal-width bins as the batch size, draws one example from each populated bin with replacement, then fills any remaining batch slots from populated bins. This upsamples underrepresented score ranges; validation/test data is not resampled.

You can also train directly from a Hugging Face dataset:

```bash
poetry run python scripts/sbert_training.py --use-wandb --wandb-project cardioner-sbert \
  --wandb-tag miriad --wandb-tag nl --wandb-tag biencoder \
  bi-encoder \
  --model-name CLTL/MedRoBERTa.nl \
  --hf-dataset UMCU/MIRIAD4.4.nl \
  --dataset-split train \
  --text-col-1 question \
  --text-col-2 answer \
  --objective mnrl \
  --max-seq-length 512 \
  --attn-implementation eager \
  --validate-token-ids \
  --output-dir ./output/medroberta-miriad-bi
```

If you encounter CUDA `device-side assert` / `ScatterGatherKernel` errors, use:
- `--attn-implementation eager` (more stable than `sdpa` on some stacks)
- `--validate-token-ids` (preflight tokenizer/model vocab mismatch detection)

Bi-encoder and sparse-encoder checkpoints are saved every epoch by default under:
- `<output-dir>/checkpoints`

Use `--no-save-every-epoch` to disable this.

### Weights & Biases

Enable logging with:
- `--use-wandb`
- optional: `--wandb-project`, `--wandb-entity`, `--wandb-run-name`, repeatable `--wandb-tag`
- optional: `--wandb-loss-log-percent` (default `10`) to log `train/loss` every X% of each epoch (bi/sparse modes)

The callback logs evaluation scores (`eval_score`) when the underlying `fit()` method triggers callbacks.

### Hugging Face token from `.env`

`scripts/sbert_training.py` automatically loads `.env` (via `python-dotenv`).
If `.env` contains `HF_TOKEN=...`, the script maps it to `HUGGINGFACE_HUB_TOKEN` at runtime,
so dataset/model downloads use authenticated Hugging Face rate limits.

Example `.env`:

```dotenv
HF_TOKEN=hf_xxx
WANDB_API_KEY=xxx
```
