"""Add meta_mesh_ids / meta_mesh_terms from UMCU/pubmedabstracts_2025 to UMCU/PubmedAbstracts_Dutch_v1.

Join: PubmedAbstracts_Dutch_v1.pmid == pubmedabstracts_2025.meta_pmid

Pipeline (resumable, memory-bounded):
  1. Download parquet files of both datasets locally (once).
  2. Extract a slim (pmid_key, meta_mesh_ids, meta_mesh_terms) parquet from the 40GB source.
  3. Loop over N hash buckets of the pmid: for bucket k, dedup the source keys of that bucket and
     LEFT JOIN them to the Dutch rows of the same bucket. Each Dutch row lands in exactly one bucket.
  4. Every file is written to *.tmp and renamed on success, so interrupted runs never leave corrupt
     files; finished files are skipped on re-run.

HF_TOKEN is read from .env (optional for public datasets).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import duckdb
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

DUTCH_REPO = "UMCU/PubmedAbstracts_Dutch_v1"
SOURCE_REPO = "UMCU/pubmedabstracts_2025"

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "output/pubmed_dutch_with_mesh"))
WORK_DIR = OUTPUT_DIR / "_work"
N_BUCKETS = int(os.getenv("N_BUCKETS", "20"))
DUCKDB_THREADS = int(os.getenv("DUCKDB_THREADS", "4"))
DUCKDB_MEMORY_LIMIT = os.getenv("DUCKDB_MEMORY_LIMIT", "16GB")
COMPRESSION = os.getenv("OUTPUT_COMPRESSION", "zstd").upper()
ROW_GROUP_SIZE = int(os.getenv("OUTPUT_ROW_GROUP_SIZE", "100000"))


def sql_list(paths: list[Path]) -> str:
    return "[" + ", ".join(repr(p.as_posix()) for p in paths) + "]"


def copy_atomic(con: duckdb.DuckDBPyConnection, query: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    con.execute(
        f"COPY ({query}) TO '{tmp.as_posix()}' "
        f"(FORMAT PARQUET, COMPRESSION {COMPRESSION}, ROW_GROUP_SIZE {ROW_GROUP_SIZE})"
    )
    tmp.rename(dest)


def download(repo_id: str, token: str | None) -> list[Path]:
    local_dir = WORK_DIR / "hf" / repo_id.replace("/", "__")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=["*.parquet"],
        local_dir=local_dir,
        token=token,
    )
    files = sorted(
        p
        for p in local_dir.rglob("*.parquet")
        if p.is_file() and ".cache" not in p.relative_to(local_dir).parts
    )
    if not files:
        raise RuntimeError(f"No parquet files downloaded for {repo_id}")
    return files


def main() -> None:
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    t0 = time.time()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = WORK_DIR / "duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("1) Downloading datasets (resumable)...", flush=True)
    dutch_files = download(DUTCH_REPO, hf_token)
    source_files = download(SOURCE_REPO, hf_token)
    print(f"   Dutch files: {len(dutch_files)}, source files: {len(source_files)} "
          f"({time.time() - t0:.0f}s)", flush=True)

    con = duckdb.connect()
    con.execute(f"SET threads={DUCKDB_THREADS}")
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}'")
    con.execute(f"SET temp_directory='{tmp_dir.as_posix()}'")
    con.execute("SET preserve_insertion_order=false")

    dutch_sql = f"read_parquet({sql_list(dutch_files)}, union_by_name=true)"
    source_sql = f"read_parquet({sql_list(source_files)})"

    print("   Source schema (relevant columns):", flush=True)
    for name, dtype, *_ in con.execute(f"DESCRIBE SELECT * FROM {source_sql}").fetchall():
        if name in ("meta_pmid", "meta_mesh_ids", "meta_mesh_terms"):
            print(f"     {name}: {dtype}", flush=True)
    for name, dtype, *_ in con.execute(f"DESCRIBE SELECT * FROM {dutch_sql}").fetchall():
        if name == "pmid":
            print(f"     dutch.pmid: {dtype}", flush=True)

    slim_file = WORK_DIR / "mesh_slim.parquet"
    if slim_file.exists():
        print("2) Slim mesh file exists, reusing.", flush=True)
    else:
        print("2) Extracting slim (pmid, mesh) file from source...", flush=True)
        copy_atomic(
            con,
            f"""
            SELECT CAST(meta_pmid AS VARCHAR) AS pmid_key, meta_mesh_ids, meta_mesh_terms
            FROM {source_sql}
            WHERE meta_pmid IS NOT NULL
            """,
            slim_file,
        )
    print(f"   done ({time.time() - t0:.0f}s)", flush=True)

    print(f"3) Joining in {N_BUCKETS} buckets...", flush=True)
    for k in range(N_BUCKETS):
        out_file = OUTPUT_DIR / f"part-{k:05d}.parquet"
        if out_file.exists():
            print(f"   [{k + 1}/{N_BUCKETS}] exists, skipping", flush=True)
            continue
        copy_atomic(
            con,
            f"""
            WITH mesh AS (
                SELECT pmid_key,
                       any_value(meta_mesh_ids) AS meta_mesh_ids,
                       any_value(meta_mesh_terms) AS meta_mesh_terms
                FROM read_parquet('{slim_file.as_posix()}')
                WHERE hash(pmid_key) % {N_BUCKETS} = {k}
                GROUP BY pmid_key
            )
            SELECT d.*, m.meta_mesh_ids, m.meta_mesh_terms
            FROM {dutch_sql} d
            LEFT JOIN mesh m ON CAST(d.pmid AS VARCHAR) = m.pmid_key
            WHERE hash(CAST(d.pmid AS VARCHAR)) % {N_BUCKETS} = {k}
            """,
            out_file,
        )
        print(f"   [{k + 1}/{N_BUCKETS}] wrote {out_file.name} ({time.time() - t0:.0f}s)", flush=True)

    print("4) Validating...", flush=True)
    out_files = sorted(OUTPUT_DIR.glob("part-*.parquet"))
    n_out, n_ids, n_terms, n_distinct = con.execute(
        f"""
        SELECT count(*), count(meta_mesh_ids), count(meta_mesh_terms), count(DISTINCT pmid)
        FROM read_parquet({sql_list(out_files)})
        """
    ).fetchone()
    n_in = con.execute(f"SELECT count(*) FROM {dutch_sql}").fetchone()[0]

    print("--- Summary ---")
    print(f"Output shards:             {len(out_files)}")
    print(f"Dutch input rows:          {n_in}")
    print(f"Rows output:               {n_out}  (match: {n_in == n_out})")
    print(f"Distinct pmids in output:  {n_distinct}")
    print(f"Rows with meta_mesh_ids:   {n_ids} ({n_ids / max(n_out, 1):.1%})")
    print(f"Rows with meta_mesh_terms: {n_terms}")
    print(f"Output directory:          {OUTPUT_DIR.resolve()}")
    print(f"Total time:                {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
