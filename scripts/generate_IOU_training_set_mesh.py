"""
Generate (text1, text2, score) tuples where the score is a set-overlap similarity
(Jaccard/IoU by default) between the MeSH-id sets of two documents.

Intended for training cross-encoders (regression on the score) and bi-encoders
(e.g. CoSENT/AnglE/CosineSimilarityLoss on the score, or MNRL on high-score pairs).

Data structure
--------------
Per row we have: a document id (pmid), a MeSH-id list and a text.
The "pmid, mesh_id_1, mesh_id_2, ..." table is represented as a sparse binary
document x MeSH incidence matrix (CSR, one row per pmid). From it we derive:
    * row-wise set sizes            |A|
    * an inverted index (CSC)       mesh_id -> pmids, used for candidate generation
    * intersections via sparse dot  |A n B| = X[B] . x_A
so that |A u B| = |A| + |B| - |A n B| and all measures follow cheaply.

Pair generation per seed document
---------------------------------
1. Candidates: walk the seed's MeSH ids from rarest to most frequent and collect
   documents from the inverted index until `max_candidates` is reached
   (rare shared ids -> likely high overlap).
2. Random documents (`num_random`) are added to cover the low/zero-overlap range.
3. Scores are computed exactly for all of these and `pairs_per_seed` pairs are
   selected (stratified over score bins by default, so the score distribution
   is not dominated by near-zero pairs).
Pairs are de-duplicated symmetrically across seeds.

Train/dev/test split
--------------------
With --dev_fraction/--test_fraction > 0, filtered documents are assigned to a
split by a deterministic hash of the pmid (stable across runs, filter settings
and dataset versions; change with --split_salt). Each split gets its own index,
so pairs never cross splits and no pmid/text appears in more than one split.
--seed_num is distributed proportionally over the splits.

Examples
--------
    python scripts/generate_IOU_training_set_mesh.py --output_path output/mesh_pairs.parquet

    python scripts/generate_IOU_training_set_mesh.py \
        --parquet_path data/pubmed_nl/*.parquet \
        --seed_num 50000 --pairs_per_seed 20 --similarity dice --idf_weighting

    # 90/5/5 split -> mesh_pairs_{train,dev,test}.parquet + mesh_pairs_splits.parquet
    python scripts/generate_IOU_training_set_mesh.py --output_path output/mesh_pairs.parquet \
        --dev_fraction 0.05 --test_fraction 0.05

    # programmatic, batched
    from scripts.generate_IOU_training_set_mesh import MeshPairGenerator, load_documents
    df = load_documents(hf_dataset="UMCU/PubmedAbstracts_Dutch_v1_with_MeSH")
    gen = MeshPairGenerator.from_frame(df, min_text_length=16, min_ids=2)
    for batch in gen.iter_batches(batch_size=4096):   # polars.DataFrame batches
        ...
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterator, Literal, Sequence

import numpy as np
import polars as pl
from scipy import sparse

logger = logging.getLogger(__name__)

SimilarityName = Literal["jaccard", "dice", "overlap", "cosine", "tversky"]
QualifierMode = Literal["drop", "keep", "attach"]
SamplingName = Literal["stratified", "top", "random"]

DEFAULT_HF_DATASET = "UMCU/PubmedAbstracts_Dutch_v1_with_MeSH"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_documents(
    hf_dataset: str | None = DEFAULT_HF_DATASET,
    parquet_path: str | None = None,
    hf_split: str = "train",
    id_column: str = "pmid",
    text_column: str = "text",
    ids_column: str | None = "meta_mesh_ids",
    terms_column: str | None = None,
    hf_token: str | None = None,
) -> pl.DataFrame:
    """Load document text plus optional MeSH id and/or term lists."""
    columns = [id_column, text_column]
    if ids_column is not None:
        columns.append(ids_column)
    if terms_column is not None:
        columns.append(terms_column)
    columns = list(dict.fromkeys(columns))
    if parquet_path:
        logger.info("Reading local parquet: %s", parquet_path)
        df = pl.scan_parquet(parquet_path).select(columns).collect()
    else:
        from datasets import load_dataset

        logger.info("Loading HF dataset: %s [%s]", hf_dataset, hf_split)
        try:
            ds = load_dataset(
                hf_dataset, split=hf_split, columns=columns, token=hf_token
            )
        except (TypeError, ValueError):
            ds = load_dataset(hf_dataset, split=hf_split, token=hf_token).select_columns(columns)
        df = pl.from_arrow(ds.data.table).select(columns)

    rename = {id_column: "pmid", text_column: "text"}
    if ids_column is not None:
        rename[ids_column] = "mesh_ids"
    if terms_column is not None:
        rename[terms_column] = "mesh_terms"
    return df.rename(rename)


# --------------------------------------------------------------------------- #
# Filtering / mesh table
# --------------------------------------------------------------------------- #
def prepare_documents(
    df: pl.DataFrame,
    min_text_length: int = 16,
    min_ids: int = 2,
    qualifier_mode: QualifierMode = "drop",
    exclude_ids: Sequence[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Apply filters; return docs (pmid, text) and the long (pmid, mesh_id) table."""
    base = (
        df.filter(
            pl.col("text").is_not_null()
            & (pl.col("text").str.strip_chars().str.len_chars() >= min_text_length)
            & pl.col("mesh_ids").is_not_null()
            & (pl.col("mesh_ids").list.len() > 0)
        )
        .unique("pmid", keep="first", maintain_order=True)
    )
    logger.info("%d / %d rows after text/null filters", base.height, df.height)

    long = (
        base.select("pmid", "mesh_ids")
        .explode("mesh_ids", empty_as_null=True)
        .rename({"mesh_ids": "mesh_id"})
        .filter(pl.col("mesh_id").is_not_null() & (pl.col("mesh_id") != ""))
        .with_columns(pl.col("mesh_id").str.starts_with("Q").alias("is_qualifier"))
    )

    if qualifier_mode == "drop":
        long = long.filter(~pl.col("is_qualifier"))
    elif qualifier_mode == "attach":
        # Qualifiers follow their descriptor in the list: D1, Q1, Q2, D2, ...
        # -> tokens D1, D1/Q1, D1/Q2, D2, ...
        long = (
            long.with_columns(
                pl.when(~pl.col("is_qualifier"))
                .then(pl.col("mesh_id"))
                .otherwise(None)
                .forward_fill()
                .over("pmid")
                .alias("descriptor")
            )
            .with_columns(
                pl.when(pl.col("is_qualifier"))
                .then(pl.col("descriptor") + "/" + pl.col("mesh_id"))
                .otherwise(pl.col("mesh_id"))
                .alias("mesh_id")
            )
            .filter(pl.col("mesh_id").is_not_null())
        )
    elif qualifier_mode != "keep":
        raise ValueError(f"Unknown qualifier_mode: {qualifier_mode}")

    if exclude_ids:
        long = long.filter(~pl.col("mesh_id").is_in(list(exclude_ids)))

    long = long.select("pmid", "mesh_id").unique(maintain_order=True)

    keep = long.group_by("pmid").len().filter(pl.col("len") >= min_ids).select("pmid")
    docs = base.select("pmid", "text").join(keep, on="pmid", how="semi")
    long = long.join(keep, on="pmid", how="semi")
    logger.info("%d documents with >= %d MeSH ids", docs.height, min_ids)
    return docs, long


def _uniform_hash(ids: pl.Series, salt: int = 0) -> np.ndarray:
    """Deterministic per-id value in [0, 1), independent of row order, filters and library versions."""
    if ids.dtype.is_integer():
        # splitmix64 finaliser
        x = ids.to_numpy().astype(np.uint64) ^ np.uint64(salt & 0xFFFFFFFFFFFFFFFF)
        with np.errstate(over="ignore"):
            x = x + np.uint64(0x9E3779B97F4A7C15)
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            x = x ^ (x >> np.uint64(31))
    else:
        import hashlib

        x = np.array(
            [
                int.from_bytes(hashlib.blake2b(f"{salt}:{v}".encode(), digest_size=8).digest(), "little")
                for v in ids.cast(pl.Utf8).to_list()
            ],
            dtype=np.uint64,
        )
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def assign_splits(pmids: pl.Series, split_fractions: dict[str, float], salt: int = 0) -> pl.DataFrame:
    """Hash-based pmid -> split assignment. A pmid keeps its split across runs and dataset versions."""
    names = [n for n, f in split_fractions.items() if f > 0]
    fracs = np.array([split_fractions[n] for n in names], dtype=np.float64)
    if len(names) == 0 or np.any(fracs < 0):
        raise ValueError(f"Invalid split fractions: {split_fractions}")
    bounds = np.cumsum(fracs / fracs.sum())
    u = _uniform_hash(pmids, salt)
    idx = np.minimum(np.searchsorted(bounds, u, side="right"), len(names) - 1)
    return pl.DataFrame({"pmid": pmids, "split": np.asarray(names)[idx]})


# --------------------------------------------------------------------------- #
# Similarity
# --------------------------------------------------------------------------- #
def set_similarity(
    inter: np.ndarray,
    size_a: np.ndarray | float,
    size_b: np.ndarray,
    method: SimilarityName = "jaccard",
    alpha: float = 0.5,
    beta: float = 0.5,
) -> np.ndarray:
    """Vectorised set similarity from (weighted) cardinalities.

    jaccard : |A n B| / |A u B|                           (standard IoU)
    dice    : 2|A n B| / (|A| + |B|)                      (>= jaccard)
    overlap : |A n B| / min(|A|, |B|)                     (most relaxed; 1 if one set contains the other)
    cosine  : |A n B| / sqrt(|A| |B|)
    tversky : |A n B| / (|A n B| + a|A - B| + b|B - A|)   (a=b=1 -> jaccard, a=b=0.5 -> dice; A = seed)
    """
    inter = np.asarray(inter, dtype=np.float64)
    size_a = np.asarray(size_a, dtype=np.float64)
    size_b = np.asarray(size_b, dtype=np.float64)

    if method == "jaccard":
        denom = size_a + size_b - inter
        num = inter
    elif method == "dice":
        denom = size_a + size_b
        num = 2.0 * inter
    elif method == "overlap":
        denom = np.minimum(size_a, size_b)
        num = inter
    elif method == "cosine":
        denom = np.sqrt(size_a * size_b)
        num = inter
    elif method == "tversky":
        denom = inter + alpha * (size_a - inter) + beta * (size_b - inter)
        num = inter
    else:
        raise ValueError(f"Unknown similarity: {method}")

    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(denom > 0, num / denom, 0.0)
    return np.clip(score, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #
class MeshPairGenerator:
    def __init__(
        self,
        pmids: np.ndarray,
        texts: pl.Series,
        X: sparse.csr_matrix,
        vocab: np.ndarray,
        *,
        seed_num: int = 100_000,
        pairs_per_seed: int = 10,
        similarity: SimilarityName = "jaccard",
        tversky_alpha: float = 0.5,
        tversky_beta: float = 0.5,
        idf_weighting: bool = False,
        sampling: SamplingName = "stratified",
        n_bins: int = 10,
        max_candidates: int = 2000,
        num_random: int = 50,
        min_score: float = 0.0,
        max_score: float = 1.0,
        random_state: int = 42,
    ):
        self.pmids = pmids
        self.texts = texts
        self.X = X.tocsr()
        self.X.sort_indices()
        self.Xc = self.X.tocsc()
        self.vocab = vocab
        self.n_docs, self.n_ids = self.X.shape

        self.seed_num = seed_num
        self.pairs_per_seed = pairs_per_seed
        self.similarity = similarity
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.sampling = sampling
        self.n_bins = n_bins
        self.max_candidates = max_candidates
        self.num_random = num_random
        self.min_score = min_score
        self.max_score = max_score
        self.rng = np.random.default_rng(random_state)

        self.doc_freq = np.diff(self.Xc.indptr)
        if idf_weighting:
            # Shared rare ids count more than shared check-tags such as 'Humans'.
            self.weights = np.log(self.n_docs / np.maximum(self.doc_freq, 1)).astype(
                np.float64
            )
        else:
            self.weights = np.ones(self.n_ids, dtype=np.float64)
        self.sizes = self.X @ self.weights
        self.counts = np.diff(self.X.indptr)

        logger.info(
            "Index: %d documents, %d distinct MeSH ids, mean set size %.2f",
            self.n_docs,
            self.n_ids,
            self.counts.mean() if self.n_docs else 0.0,
        )

    # ------------------------------------------------------------------ #
    @classmethod
    def from_frame(
        cls,
        df: pl.DataFrame,
        min_text_length: int = 16,
        min_ids: int = 2,
        qualifier_mode: QualifierMode = "drop",
        exclude_ids: Sequence[str] | None = None,
        mesh_table_out: str | None = None,
        **kwargs,
    ) -> "MeshPairGenerator":
        """Build the index from a frame with columns pmid, text, mesh_ids."""
        docs, long = prepare_documents(df, min_text_length, min_ids, qualifier_mode, exclude_ids)
        if mesh_table_out:
            long.write_parquet(mesh_table_out)
            logger.info("Wrote pmid/mesh_id table to %s", mesh_table_out)
        return cls.from_tables(docs, long, **kwargs)

    @classmethod
    def from_frame_splits(
        cls,
        df: pl.DataFrame,
        split_fractions: dict[str, float],
        split_salt: int = 0,
        min_text_length: int = 16,
        min_ids: int = 2,
        qualifier_mode: QualifierMode = "drop",
        exclude_ids: Sequence[str] | None = None,
        mesh_table_out: str | None = None,
        seed_num: int = 100_000,
        **kwargs,
    ) -> tuple[dict[str, "MeshPairGenerator"], pl.DataFrame]:
        """Split documents by pmid and build one independent index per split.

        Pairs (and IDF statistics) never cross splits, so no pmid/text occurs in
        more than one split. `seed_num` is distributed proportionally to the
        split fractions. Returns ({split: generator}, pmid->split table).
        """
        docs, long = prepare_documents(df, min_text_length, min_ids, qualifier_mode, exclude_ids)
        split_table = assign_splits(docs["pmid"], split_fractions, split_salt)
        if mesh_table_out:
            long.join(split_table, on="pmid").write_parquet(mesh_table_out)
            logger.info("Wrote pmid/mesh_id/split table to %s", mesh_table_out)

        total = sum(split_fractions.values())
        gens: dict[str, MeshPairGenerator] = {}
        for name, frac in split_fractions.items():
            if frac <= 0:
                continue
            split_pmids = split_table.filter(pl.col("split") == name).select("pmid")
            d = docs.join(split_pmids, on="pmid", how="semi")
            n_seeds = max(1, round(seed_num * frac / total))
            logger.info("Split '%s': %d documents, %d seeds", name, d.height, n_seeds)
            gens[name] = cls.from_tables(
                d, long.join(split_pmids, on="pmid", how="semi"), seed_num=n_seeds, **kwargs
            )
        return gens, split_table

    @classmethod
    def from_tables(
        cls, docs: pl.DataFrame, long: pl.DataFrame, **kwargs
    ) -> "MeshPairGenerator":
        """Build the index from docs (pmid, text) and the long (pmid, mesh_id) table."""
        if docs.height < 2:
            raise ValueError("Fewer than 2 documents left after filtering.")
        docs = docs.with_row_index("doc_idx")
        long = long.join(docs.select("pmid", "doc_idx"), on="pmid", how="inner")
        long = long.with_columns(
            (pl.col("mesh_id").rank("dense") - 1).cast(pl.Int64).alias("id_idx")
        )

        vocab_df = long.select("id_idx", "mesh_id").unique().sort("id_idx")
        rows = long["doc_idx"].to_numpy().astype(np.int64)
        cols = long["id_idx"].to_numpy()
        X = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float64), (rows, cols)),
            shape=(docs.height, vocab_df.height),
        )
        X.data[:] = 1.0  # binary, guards against any residual duplicates

        return cls(
            pmids=docs["pmid"].to_numpy(),
            texts=docs["text"],
            X=X,
            vocab=vocab_df["mesh_id"].to_numpy(),
            **kwargs,
        )

    # ------------------------------------------------------------------ #
    def _candidates(self, seed: int, seed_ids: np.ndarray) -> np.ndarray:
        order = seed_ids[np.argsort(self.doc_freq[seed_ids], kind="stable")]
        parts, total = [], 0
        for t in order:
            post = self.Xc.indices[self.Xc.indptr[t] : self.Xc.indptr[t + 1]]
            need = self.max_candidates - total
            if len(post) > need:
                parts.append(self.rng.choice(post, size=need, replace=False))
                break
            parts.append(post)
            total += len(post)
        if self.num_random > 0:
            parts.append(self.rng.integers(0, self.n_docs, size=self.num_random))
        cands = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)
        return cands[cands != seed]

    def _order(self, scores: np.ndarray) -> np.ndarray:
        n = len(scores)
        if self.sampling == "random":
            return self.rng.permutation(n)
        if self.sampling == "top":
            return np.lexsort((self.rng.random(n), -scores))
        # stratified: round-robin over score bins, random within/among bins
        bins = np.minimum((scores * self.n_bins).astype(np.int64), self.n_bins - 1)
        perm = self.rng.permutation(n)
        b = bins[perm]
        srt = np.argsort(b, kind="stable")
        sb = b[srt]
        rank = np.empty(n, dtype=np.int64)
        rank[srt] = np.arange(n) - np.searchsorted(sb, sb, side="left")
        return perm[np.lexsort((self.rng.random(n), rank))]

    def iter_pair_indices(self) -> Iterator[tuple[int, int, float, int]]:
        """Yield (doc_idx_seed, doc_idx_other, score, n_shared) tuples."""
        n_seeds = min(self.seed_num, self.n_docs)
        seeds = self.rng.choice(self.n_docs, size=n_seeds, replace=False)
        seen: set[int] = set()
        seed_vec = np.zeros(self.n_ids, dtype=np.float64)
        seed_ind = np.zeros(self.n_ids, dtype=np.float64)

        for i, s in enumerate(seeds):
            s = int(s)
            ids = self.X.indices[self.X.indptr[s] : self.X.indptr[s + 1]]
            cands = self._candidates(s, ids)
            if len(cands) == 0:
                continue

            seed_vec[ids] = self.weights[ids]
            seed_ind[ids] = 1.0
            sub = self.X[cands]
            inter_w = sub @ seed_vec
            n_shared = (sub @ seed_ind).astype(np.int64)
            seed_vec[ids] = 0.0
            seed_ind[ids] = 0.0

            scores = set_similarity(
                inter_w,
                self.sizes[s],
                self.sizes[cands],
                self.similarity,
                self.tversky_alpha,
                self.tversky_beta,
            )
            mask = (scores >= self.min_score) & (scores <= self.max_score)
            if not mask.any():
                continue
            cands, scores, n_shared = cands[mask], scores[mask], n_shared[mask]

            taken = 0
            for j in self._order(scores):
                c = int(cands[j])
                key = min(s, c) * self.n_docs + max(s, c)
                if key in seen:
                    continue
                seen.add(key)
                yield s, c, float(scores[j]), int(n_shared[j])
                taken += 1
                if taken >= self.pairs_per_seed:
                    break

            if (i + 1) % 10_000 == 0:
                logger.info("Processed %d / %d seeds, %d pairs", i + 1, n_seeds, len(seen))

    def _to_frame(self, a: list[int], b: list[int], sc: list[float], ns: list[int]) -> pl.DataFrame:
        a_idx, b_idx = np.asarray(a), np.asarray(b)
        return pl.DataFrame(
            {
                "pmid1": self.pmids[a_idx],
                "pmid2": self.pmids[b_idx],
                "text1": self.texts.gather(a_idx),
                "text2": self.texts.gather(b_idx),
                "score": np.asarray(sc, dtype=np.float32),
                "n_shared": np.asarray(ns, dtype=np.int32),
                "n_ids1": self.counts[a_idx].astype(np.int32),
                "n_ids2": self.counts[b_idx].astype(np.int32),
            }
        )

    def iter_batches(self, batch_size: int = 10_000) -> Iterator[pl.DataFrame]:
        """Yield polars DataFrames of at most `batch_size` pairs."""
        a, b, sc, ns = [], [], [], []
        for s, c, score, n in self.iter_pair_indices():
            a.append(s)
            b.append(c)
            sc.append(score)
            ns.append(n)
            if len(a) >= batch_size:
                yield self._to_frame(a, b, sc, ns)
                a, b, sc, ns = [], [], [], []
        if a:
            yield self._to_frame(a, b, sc, ns)

    def iter_tuples(self, batch_size: int = 10_000) -> Iterator[list[tuple[str, str, float]]]:
        """Yield batches of plain (text1, text2, score) tuples."""
        for df in self.iter_batches(batch_size):
            yield list(zip(df["text1"].to_list(), df["text2"].to_list(), df["score"].to_list()))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate (text1, text2, MeSH-set similarity) pairs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_argument_group("data")
    src.add_argument("--hf_dataset", default=DEFAULT_HF_DATASET)
    src.add_argument("--hf_split", default="train")
    src.add_argument("--parquet_path", default=None, help="Local parquet file/dir/glob; overrides --hf_dataset.")
    src.add_argument("--id_column", default="pmid")
    src.add_argument("--text_column", default="text")
    src.add_argument("--ids_column", default="meta_mesh_ids")

    flt = p.add_argument_group("filters")
    flt.add_argument("--min_text_length", type=int, default=16, help="Minimum text length in characters.")
    flt.add_argument("--min_ids", type=int, default=2, help="Minimum MeSH-set size (after qualifier handling/dedup).")
    flt.add_argument(
        "--qualifier_mode",
        choices=["drop", "keep", "attach"],
        default="drop",
        help="Q-ids (subheadings): drop them, keep them as separate ids, or attach them to their descriptor (D/Q).",
    )
    flt.add_argument("--exclude_ids", nargs="*", default=None, help="MeSH ids to ignore, e.g. D006801 D008297 D005260.")

    smp = p.add_argument_group("sampling")
    smp.add_argument("--seed_num", type=int, default=100_000)
    smp.add_argument("--pairs_per_seed", type=int, default=10)
    smp.add_argument("--sampling", choices=["stratified", "top", "random"], default="stratified")
    smp.add_argument("--n_bins", type=int, default=10, help="Score bins for stratified sampling.")
    smp.add_argument("--max_candidates", type=int, default=2000, help="Max overlap candidates per seed.")
    smp.add_argument("--num_random", type=int, default=50, help="Random (mostly low-overlap) candidates per seed.")
    smp.add_argument("--min_score", type=float, default=0.0)
    smp.add_argument("--max_score", type=float, default=1.0)
    smp.add_argument("--random_state", type=int, default=42)

    sim = p.add_argument_group("similarity")
    sim.add_argument("--similarity", choices=["jaccard", "dice", "overlap", "cosine", "tversky"], default="jaccard")
    sim.add_argument("--tversky_alpha", type=float, default=0.5)
    sim.add_argument("--tversky_beta", type=float, default=0.5)
    sim.add_argument("--idf_weighting", action="store_true", help="Weight ids by IDF (weighted set cardinalities).")

    spl = p.add_argument_group("train/dev/test split (by pmid, no document shared between splits)")
    spl.add_argument("--dev_fraction", type=float, default=0.0, help="Fraction of documents for dev; 0 disables.")
    spl.add_argument("--test_fraction", type=float, default=0.0, help="Fraction of documents for test; 0 disables.")
    spl.add_argument("--split_salt", type=int, default=0, help="Salt for the deterministic pmid hash.")

    out = p.add_argument_group("output")
    out.add_argument(
        "--output_path",
        default="output/mesh_iou_pairs.parquet",
        help="With splits enabled, written as <stem>_{train,dev,test}.parquet plus <stem>_splits.parquet.",
    )
    out.add_argument("--batch_size", type=int, default=10_000)
    out.add_argument("--mesh_table_out", default=None, help="Optionally write the (pmid, mesh_id) table to parquet.")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    df = load_documents(
        hf_dataset=args.hf_dataset,
        parquet_path=args.parquet_path,
        hf_split=args.hf_split,
        id_column=args.id_column,
        text_column=args.text_column,
        ids_column=args.ids_column,
    )
    common = dict(
        min_text_length=args.min_text_length,
        min_ids=args.min_ids,
        qualifier_mode=args.qualifier_mode,
        exclude_ids=args.exclude_ids,
        mesh_table_out=args.mesh_table_out,
        seed_num=args.seed_num,
        pairs_per_seed=args.pairs_per_seed,
        similarity=args.similarity,
        tversky_alpha=args.tversky_alpha,
        tversky_beta=args.tversky_beta,
        idf_weighting=args.idf_weighting,
        sampling=args.sampling,
        n_bins=args.n_bins,
        max_candidates=args.max_candidates,
        num_random=args.num_random,
        min_score=args.min_score,
        max_score=args.max_score,
        random_state=args.random_state,
    )

    dev, test = args.dev_fraction, args.test_fraction
    if dev < 0 or test < 0 or dev + test >= 1:
        raise ValueError("--dev_fraction and --test_fraction must be >= 0 and sum to < 1.")

    if dev == 0 and test == 0:
        gen = MeshPairGenerator.from_frame(df, **common)
        del df
        write_pairs(gen, args.output_path, args.batch_size)
        return

    gens, split_table = MeshPairGenerator.from_frame_splits(
        df,
        split_fractions={"train": 1.0 - dev - test, "dev": dev, "test": test},
        split_salt=args.split_salt,
        **common,
    )
    del df
    out = Path(args.output_path)
    split_path = out.with_name(f"{out.stem}_splits{out.suffix}")
    split_table.write_parquet(split_path)
    logger.info("Wrote pmid->split assignment to %s", split_path)
    for name, gen in gens.items():
        write_pairs(gen, str(out.with_name(f"{out.stem}_{name}{out.suffix}")), args.batch_size)


def write_pairs(gen: MeshPairGenerator, path: str, batch_size: int) -> int:
    import pyarrow.parquet as pq

    writer, n_pairs = None, 0
    hist = np.zeros(10, dtype=np.int64)
    try:
        for batch in gen.iter_batches(batch_size):
            table = batch.to_arrow()
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema)
            writer.write_table(table)
            n_pairs += batch.height
            hist += np.histogram(batch["score"].to_numpy(), bins=10, range=(0.0, 1.0))[0]
    finally:
        if writer is not None:
            writer.close()

    logger.info("Wrote %d pairs to %s", n_pairs, path)
    for k, c in enumerate(hist):
        logger.info("  score [%.1f, %.1f%s: %d", k / 10, (k + 1) / 10, "]" if k == 9 else ")", c)
    return n_pairs


if __name__ == "__main__":
    main()
