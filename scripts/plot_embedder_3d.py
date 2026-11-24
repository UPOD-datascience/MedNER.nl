"""Encode documents and plot every pair of reduced embedding dimensions as KDE contours.

PCA is available with the project's scikit-learn dependency. UMAP is available with
`umap-learn`. The plot uses Matplotlib and Seaborn; coordinates and metadata are also
written to a CSV file.

Examples
--------
    # PCA from a trained bi-encoder and local parquet data; plots all 15 pairs
    # among the six reduced dimensions
    python scripts/plot_embedder_3d.py \\
        --model-name output/mesh-bi \\
        --parquet-path output/pubmed_dutch_with_mesh \\
        --N 5000 --reducer pca --output output/mesh-bi-pairs.png

    # BERTopic coloring with Dutch stopwords removed from c-TF-IDF terms
    python scripts/plot_embedder_3d.py \\
        --model-name output/mesh-bi \\
        --N 5000 --color-by-topic \\
        --output output/mesh-bi-topics-pairs.png

The full source is scanned, but a reservoir sampler keeps only N documents in
memory. Embeddings and reduced coordinates are then calculated for that sample.
"""

from __future__ import annotations

import argparse
import glob
import logging

from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, cast

import numpy as np

logger = logging.getLogger("plot_embedder_3d")
DEFAULT_HF_DATASET = "UMCU/PubmedAbstracts_Dutch_v1_with_MeSH"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Encode N documents and plot pairwise density contours for reduced embeddings.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-name", required=True, help="SentenceTransformer model name or saved bi-encoder path")
    parser.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET)
    parser.add_argument("--hf-config", default=None)
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--parquet-path", default=None, help="Local parquet file, directory or glob; overrides the HF source")
    parser.add_argument("--id-column", default="pmid")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--mesh-ids-column", default="meta_mesh_ids", help="MeSH-id list shown on point hover")
    parser.add_argument("--color-column", default=None, help="Optional metadata column used to color points (legend hidden)")
    parser.add_argument("--color-by-topic", action="store_true", help="Use BERTopic topic assignments to color points")
    parser.add_argument(
        "--topic-model",
        default=None,
        help="SentenceTransformer model used by BERTopic; by default, reuses --model-name embeddings",
    )
    parser.add_argument("--topic-min-size", type=int, default=20, help="BERTopic minimum topic size")
    parser.add_argument(
        "--topic-language",
        choices=["dutch", "english", "none"],
        default="dutch",
        help="Stopword language for BERTopic c-TF-IDF; use none to disable filtering",
    )
    parser.add_argument("--N", "--n-samples", dest="n_samples", type=int, default=5000)
    parser.add_argument("--n-components", type=int, default=6, help="Number of reduced dimensions to plot pairwise")
    parser.add_argument("--reducer", choices=["pca", "umap"], default="pca")
    parser.add_argument(
        "--output",
        default="output/embedding_pairs.png",
        help="Output pairwise density plot path (.png, .svg, or .pdf)",
    )
    parser.add_argument("--coordinates-output", default=None, help="Optional CSV path; defaults next to the plot")
    parser.add_argument("--density-levels", type=int, default=8, help="Number of KDE fill and contour levels")
    parser.add_argument("--batch-size", type=int, default=64, help="SentenceTransformer encode batch size")
    parser.add_argument("--max-seq-length", type=int, default=None, help="Override model max sequence length")
    parser.add_argument("--device", default=None, help="SentenceTransformer device, e.g. cuda, cpu")
    parser.add_argument("--normalize-embeddings", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--umap-neighbors", type=int, default=15)
    parser.add_argument("--umap-min-dist", type=float, default=0.1)
    parser.add_argument("--umap-metric", default="cosine")
    parser.add_argument("--max-color-categories", type=int, default=20)
    return parser


def _reservoir_sample(
    rows: Iterable[dict[str, Any]],
    n_samples: int,
    rng: np.random.Generator,
    text_column: str,
    id_column: str,
    mesh_ids_column: str,
    color_column: str | None,
) -> list[dict[str, Any]]:
    """Uniformly sample rows from a stream while retaining at most n_samples."""
    sample: list[dict[str, Any]] = []
    seen = 0
    for row in rows:
        text = row.get(text_column)
        if not isinstance(text, str) or not text.strip():
            continue

        seen += 1
        item: dict[str, Any] = {
            "document_id": row.get(id_column),
            "text": text.strip(),
        }
        item["mesh_ids"] = row.get(mesh_ids_column)
        if color_column:
            item["color"] = row.get(color_column)

        if len(sample) < n_samples:
            sample.append(item)
        else:
            replacement = int(rng.integers(0, seen))
            if replacement < n_samples:
                sample[replacement] = item

    logger.info("Sampled %d documents from %d usable rows", len(sample), seen)
    return sample


def _load_sample(args: argparse.Namespace) -> list[dict[str, Any]]:
    import pyarrow.dataset as arrow_dataset

    rng = np.random.default_rng(args.seed)
    columns = list(
        dict.fromkeys(
            [args.id_column, args.text_column, args.mesh_ids_column]
            + ([args.color_column] if args.color_column else [])
        )
    )

    if args.parquet_path:
        matches = sorted(glob.glob(args.parquet_path))
        if not matches and Path(args.parquet_path).exists():
            matches = [args.parquet_path]
        if not matches:
            raise FileNotFoundError(f"No parquet files found for: {args.parquet_path}")
        dataset = arrow_dataset.dataset(matches, format="parquet")
        missing = [col for col in columns if col not in dataset.schema.names]
        if missing:
            raise ValueError(f"Missing columns in parquet source: {missing}; available: {dataset.schema.names}")
        scanner = dataset.scanner(columns=columns, batch_size=4096)
        rows = (row for batch in scanner.to_batches() for row in batch.to_pylist())
        return _reservoir_sample(
            rows,
            args.n_samples,
            rng,
            args.text_column,
            args.id_column,
            args.mesh_ids_column,
            args.color_column,
        )

    from datasets import load_dataset

    kwargs: dict[str, Any] = {
        "split": args.hf_split,
        "streaming": True,
    }
    if args.hf_config:
        ds = load_dataset(args.hf_dataset, args.hf_config, **kwargs)
    else:
        ds = load_dataset(args.hf_dataset, **kwargs)

    available = set(ds.column_names)
    missing = [col for col in columns if col not in available]
    if missing:
        raise ValueError(f"Missing columns in HF dataset: {missing}; available: {sorted(available)}")
    ds = ds.select_columns(columns)
    return _reservoir_sample(
        ds,
        args.n_samples,
        rng,
        args.text_column,
        args.id_column,
        args.mesh_ids_column,
        args.color_column,
    )


def _color_labels(values: list[Any], max_categories: int) -> list[str] | None:
    if not values:
        return None
    normalized: list[str] = []
    for value in values:
        if isinstance(value, (list, tuple)):
            # MeSH lists are ordered; the first id is used as each document's category.
            value = value[0] if value else None
        normalized.append("(missing)" if value is None else str(value))

    counts = Counter(normalized)
    allowed = {label for label, _ in counts.most_common(max_categories)}
    return [label if label in allowed else "Other" for label in normalized]


def _reduce(embeddings: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray | None]:
    if args.reducer == "pca":
        from sklearn.decomposition import PCA

        reducer = PCA(n_components=args.n_components, random_state=args.seed)
        coords = reducer.fit_transform(embeddings)
        return coords, reducer.explained_variance_ratio_

    try:
        import umap
    except ImportError as exc:
        raise ImportError("UMAP requires `umap-learn`; install it with `pip install umap-learn`.") from exc

    reducer = umap.UMAP(
        n_components=args.n_components,
        n_neighbors=min(args.umap_neighbors, len(embeddings) - 1),
        min_dist=args.umap_min_dist,
        metric=args.umap_metric,
        random_state=args.seed,
        transform_seed=args.seed,
        n_jobs=1,
    )
    return reducer.fit_transform(embeddings), None


def _topic_stop_words(language: str) -> list[str] | None:
    if language == "none":
        return None
    if language == "dutch":
        from spacy.lang.nl.stop_words import STOP_WORDS
    else:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP_WORDS
    return sorted(STOP_WORDS)


def _topic_labels(texts: list[str], embeddings: np.ndarray, args: argparse.Namespace) -> list[str]:
    try:
        from bertopic import BERTopic
    except ImportError as exc:
        raise ImportError("Topic coloring requires `bertopic`; install it with `pip install bertopic`.") from exc

    from sklearn.feature_extraction.text import CountVectorizer

    stop_words = _topic_stop_words(args.topic_language)
    vectorizer_model = CountVectorizer(stop_words=stop_words)
    logger.info(
        "Using %s stopwords for BERTopic c-TF-IDF",
        args.topic_language if stop_words is not None else "no",
    )
    topic_model = BERTopic(
        embedding_model=args.topic_model,
        min_topic_size=args.topic_min_size,
        calculate_probabilities=False,
        vectorizer_model=vectorizer_model,
        verbose=False,
    )
    if args.topic_model:
        topics, _ = topic_model.fit_transform(texts)
    else:
        topics, _ = topic_model.fit_transform(texts, embeddings=embeddings)

    labels_by_topic: dict[int, str] = {}
    for topic_id in set(topics):
        if topic_id == -1:
            labels_by_topic[topic_id] = "Outlier"
            continue
        terms = cast(list[tuple[str, float]] | None, topic_model.get_topic(topic_id)) or []
        keywords = ", ".join(term for term, _ in terms[:4])
        labels_by_topic[topic_id] = f"Topic {topic_id}: {keywords}" if keywords else f"Topic {topic_id}"

    logger.info("BERTopic identified %d topics (%d outliers)", len(set(topics) - {-1}), topics.count(-1))
    return [labels_by_topic[topic_id] for topic_id in topics]


def _format_mesh_ids(value: Any) -> str:
    if value is None:
        return "(missing)"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value) if value else "(empty)"
    return str(value)


def _plot_pairwise_density(
    coords: np.ndarray,
    labels: list[str] | None,
    args: argparse.Namespace,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        from matplotlib.lines import Line2D
    except ImportError as exc:
        raise ImportError("Pairwise density plots require seaborn and matplotlib; install them with `pip install seaborn matplotlib`.") from exc

    output_path = Path(args.output)
    if output_path.suffix.lower() not in {".png", ".svg", ".pdf"}:
        raise ValueError("--output must have a .png, .svg, or .pdf extension")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pairs = list(combinations(range(coords.shape[1]), 2))
    ncols = min(5, len(pairs))
    nrows = (len(pairs) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4 * ncols, 3.3 * nrows),
        squeeze=False,
    )

    categories = sorted(set(labels)) if labels is not None else []
    palette = sns.color_palette("husl", n_colors=max(1, len(categories)))
    colors = dict(zip(categories, palette))
    plotted_categories: set[str] = set()
    warned_categories: set[str] = set()

    for ax, (x_dim, y_dim) in zip(axes.flat, pairs):
        if labels is None:
            groups = [(None, coords[:, [x_dim, y_dim]], "C0")]
        else:
            groups = [
                (label, coords[np.asarray(labels) == label][:, [x_dim, y_dim]], colors[label])
                for label in categories
            ]

        for label, points, color in groups:
            if len(points) < 3 or np.linalg.matrix_rank(np.cov(points.T)) < 2:
                if label is not None and label not in warned_categories:
                    logger.warning("Skipping density contours for %r: too few distinct points", label)
                    warned_categories.add(label)
                continue
            for fill in (True, False):
                kde_kwargs: dict[str, Any] = {
                    "x": points[:, 0],
                    "y": points[:, 1],
                    "levels": args.density_levels,
                    "thresh": 0.05,
                    "gridsize": 80,
                    "fill": fill,
                    "alpha": 0.18 if fill else 1.0,
                    "color": color,
                    "ax": ax,
                    "warn_singular": False,
                }
                if not fill:
                    kde_kwargs["linewidths"] = 0.8
                sns.kdeplot(**kde_kwargs)
            if label is not None:
                plotted_categories.add(label)

        ax.set_title(f"Component {x_dim + 1} vs {y_dim + 1}")
        ax.set_xlabel(f"Component {x_dim + 1}")
        ax.set_ylabel(f"Component {y_dim + 1}")

    for ax in axes.flat[len(pairs) :]:
        ax.set_visible(False)

    if plotted_categories:
        legend_handles = [
            Line2D([], [], color=colors[label], label=label)
            for label in categories
            if label in plotted_categories
        ]
        fig.legend(
            handles=legend_handles,
            title="Category",
            loc="center left",
            bbox_to_anchor=(0.82, 0.5),
            fontsize="small",
        )
        right = 0.8
    else:
        right = 0.98

    fig.suptitle(f"{args.reducer.upper()} pairwise density ({len(coords):,} documents)")
    fig.tight_layout(rect=(0, 0, right, 0.96))
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    logger.info("Saved pairwise density plot to %s", output_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parser().parse_args()
    if "--parquet-path" in args.model_name:
        raise ValueError(
            "--parquet-path was parsed as part of --model-name. Add a space before "
            "--parquet-path, e.g. '--model-name output/mesh-bi --parquet-path data.parquet'."
        )
    if Path(args.output).suffix.lower() not in {".png", ".svg", ".pdf"}:
        raise ValueError("--output must have a .png, .svg, or .pdf extension")
    if args.density_levels < 1:
        raise ValueError("--density-levels must be positive.")
    if args.n_components < 2:
        raise ValueError("--n-components must be at least 2.")
    if args.n_samples < args.n_components:
        raise ValueError("--N must be at least --n-components.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if args.max_color_categories < 1:
        raise ValueError("--max-color-categories must be positive.")
    if args.topic_min_size < 2:
        raise ValueError("--topic-min-size must be at least 2.")
    if args.topic_model and not args.color_by_topic:
        raise ValueError("--topic-model requires --color-by-topic.")
    if args.color_by_topic and args.color_column:
        raise ValueError("Choose either --color-by-topic or --color-column, not both.")

    if args.parquet_path:
        logger.info("Using local parquet source: %s", args.parquet_path)
    else:
        logger.info(
            "Using HF dataset source: %s [%s]",
            args.hf_dataset,
            args.hf_split,
        )

    sample = _load_sample(args)
    if len(sample) < args.n_components:
        raise ValueError(
            f"Only {len(sample)} usable documents were found; at least {args.n_components} are required."
        )

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model_name, device=args.device)
    if args.max_seq_length is not None:
        model.max_seq_length = args.max_seq_length

    texts = [row["text"] for row in sample]
    logger.info("Encoding %d texts with batch size %d", len(texts), args.batch_size)
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=args.normalize_embeddings,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[1] < args.n_components:
        raise ValueError(
            f"Expected 2D embeddings with at least {args.n_components} dimensions, got {embeddings.shape}."
        )

    coords, explained_variance = _reduce(embeddings, args)
    if explained_variance is not None:
        logger.info("PCA explained variance ratio: %s", np.round(explained_variance, 4).tolist())
    labels = None
    if args.color_by_topic:
        labels = _topic_labels(texts, embeddings, args)
    elif args.color_column:
        labels = _color_labels([row.get("color") for row in sample], args.max_color_categories)

    _plot_pairwise_density(coords, labels, args)

    coordinates_path = (
        Path(args.coordinates_output)
        if args.coordinates_output
        else Path(args.output).with_suffix(".csv")
    )
    coordinates_path.parent.mkdir(parents=True, exist_ok=True)
    import polars as pl

    coordinate_data: dict[str, Any] = {
        args.id_column: [row["document_id"] for row in sample],
        args.mesh_ids_column: [_format_mesh_ids(row.get("mesh_ids")) for row in sample],
    }
    coordinate_data.update(
        {f"component_{index + 1}": coords[:, index] for index in range(coords.shape[1])}
    )
    if labels is not None:
        label_column = "topic" if args.color_by_topic else args.color_column
        coordinate_data[label_column] = labels
    pl.DataFrame(coordinate_data).write_csv(coordinates_path)
    logger.info("Saved sampled coordinates to %s", coordinates_path)


if __name__ == "__main__":
    main()
