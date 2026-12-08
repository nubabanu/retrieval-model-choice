# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Run one embedding model: encode the corpus, search, score, and time it. One model per process.

python -m ragbench.run_embed e5-base [--out results] [--smoke] [--probe N]

Every model runs in a process of its own, so that the peak memory belongs
to that model alone.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ragbench import data, metrics, settings
from ragbench.fetch import fetch_model
from ragbench.machine import Timer, describe, latency_summary, peak_memory_bytes
from ragbench.search import dot_scores, top_k


def smoke_subset(
    corpus: dict[str, str],
    queries: list[dict[str, Any]],
    qrels: dict[str, str],
) -> tuple[dict[str, str], list[dict[str, Any]], dict[str, str], list[str]]:
    """A few queries, their positive passages and the first 200 passages of the corpus as distractors."""
    chosen = queries[: settings.SMOKE_QUERIES]
    ids = [str(q["id"]) for q in chosen]
    keep = {qrels[q] for q in ids} | set(list(corpus)[:200])
    small = {pid: text for pid, text in corpus.items() if pid in keep}
    return small, chosen, {q: qrels[q] for q in ids}, ids


def weight_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.suffix in {".safetensors", ".bin"})


def load_embedder(key: str) -> tuple[Any, settings.Embedder, Path, float, Callable[[str], tuple[Any, float]]]:
    """Load the model, set max_seq_length, and return a timer for one query encode."""
    from sentence_transformers import SentenceTransformer

    model_settings = settings.embedder(key)
    folder = fetch_model(model_settings.repo, model_settings.revision)
    with Timer() as load:
        model = SentenceTransformer(model_settings.repo, revision=model_settings.revision, device="cpu")
        model.max_seq_length = model_settings.max_seq_length

    def time_one_query(text: str) -> tuple[Any, float]:
        with Timer() as one:
            vector = model.encode([model_settings.query_prefix + text], batch_size=1, normalize_embeddings=True)
        return vector, one.seconds

    return model, model_settings, folder, load.seconds, time_one_query


def run(key: str, out: Path, cache: Path, smoke: bool) -> dict[str, Any]:
    import torch

    model, model_settings, folder, load_seconds, time_one_query = load_embedder(key)
    corpus, queries, qrels, _ = data.load()
    if smoke:
        corpus, queries, qrels, _ = smoke_subset(corpus, queries, qrels)

    pids = list(corpus)
    passages = [model_settings.passage_prefix + corpus[pid] for pid in pids]
    texts = [model_settings.query_prefix + q["text"] for q in queries]
    with torch.inference_mode():
        with Timer() as encode_corpus:
            corpus_vectors = model.encode(
                passages, batch_size=settings.ENCODE_BATCH_SIZE, normalize_embeddings=True, convert_to_numpy=True
            )
        with Timer() as encode_queries:
            query_vectors = model.encode(
                texts, batch_size=settings.ENCODE_BATCH_SIZE, normalize_embeddings=True, convert_to_numpy=True
            )

        order = top_k(dot_scores(query_vectors, corpus_vectors), settings.RETRIEVE_DEPTH)
        rankings: dict[str, list[str]] = {
            str(q["id"]): [pids[int(i)] for i in row] for q, row in zip(queries, order, strict=True)
        }
        per_query = metrics.per_query(rankings, {q: {p} for q, p in qrels.items()})

        # Latency as a live system sees it: one query at a time, encode plus search.
        timed = queries[: settings.LATENCY_QUERIES]
        for q in timed[:5]:  # warm-up, not counted
            time_one_query(q["text"])
        encode_times: list[float] = []
        search_times: list[float] = []
        total_times: list[float] = []
        for q in timed:
            with Timer() as total:
                vector, encode_seconds = time_one_query(q["text"])
                with Timer() as search_one:
                    top_k(dot_scores(vector, corpus_vectors), settings.RETRIEVE_DEPTH)
            encode_times.append(encode_seconds)
            search_times.append(search_one.seconds)
            total_times.append(total.seconds)

    tag = "smoke-" if smoke else ""
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / f"{tag}{key}.corpus.npy", corpus_vectors)
    np.save(cache / f"{tag}{key}.queries.npy", query_vectors)
    (cache / f"{tag}{key}.ids.json").write_text(json.dumps({"passages": pids, "queries": [q["id"] for q in queries]}))
    (cache / f"{tag}{key}.rankings.json").write_text(json.dumps(rankings))

    dimensions = int(corpus_vectors.shape[1])
    result = {
        "model": {
            "key": key,
            "repo": model_settings.repo,
            "revision": model_settings.revision,
            "params_millions": model_settings.params_millions,
            "weight_file_bytes": weight_bytes(folder),
            "query_prefix": model_settings.query_prefix,
            "passage_prefix": model_settings.passage_prefix,
            "max_seq_length": model_settings.max_seq_length,
        },
        "data": {"passages": len(pids), "queries": len(queries), "smoke": smoke},
        "dimensions": dimensions,
        "index_bytes_float32": len(pids) * dimensions * 4,
        "load_seconds": load_seconds,
        "corpus_encode_seconds": encode_corpus.seconds,
        "passages_per_second": len(pids) / encode_corpus.seconds,
        "query_batch_encode_seconds": encode_queries.seconds,
        "latency_one_query": {
            "encode": latency_summary(encode_times),
            "search": latency_summary(search_times),
            "total": latency_summary(total_times),
        },
        "peak_memory_bytes": peak_memory_bytes(),
        "means": metrics.means(per_query),
        "per_query": per_query,
        "machine": describe(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{key}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def probe(key: str, passages: int, out: Path) -> dict[str, Any]:
    """Speed only: encode a fixed random sample of passages and time 20 single queries.

    For a model that is too slow to encode the whole corpus on this CPU. It
    gives no quality figures.
    """
    import random

    import torch

    model, model_settings, folder, load_seconds, time_one_query = load_embedder(key)
    corpus, queries, _, _ = data.load()
    sample = random.Random(settings.SEED).sample(sorted(corpus), passages)
    texts = [model_settings.passage_prefix + corpus[pid] for pid in sample]
    with torch.inference_mode():
        with Timer() as encode:
            model.encode(texts, batch_size=settings.ENCODE_BATCH_SIZE, normalize_embeddings=True)
        times = [time_one_query(str(q["text"]))[1] for q in queries[:25]]
    result = {
        "model": {
            "key": key,
            "repo": model_settings.repo,
            "revision": model_settings.revision,
            "weight_file_bytes": weight_bytes(folder),
        },
        "passages_encoded": passages,
        "load_seconds": load_seconds,
        "encode_seconds": encode.seconds,
        "passages_per_second": passages / encode.seconds,
        "encode_one_query": latency_summary(times[5:]),  # the first 5 are warm-up
        "peak_memory_bytes": peak_memory_bytes(),
        "machine": describe(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{key}{settings.PROBE_SUFFIX}").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=[e.key for e in settings.EMBEDDERS])
    parser.add_argument("--out", default="results/retrieval", help="directory for the result JSON, including --probe")
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--probe",
        type=int,
        default=0,
        help=f"speed only, on this many passages; write the JSON to --out as <key>{settings.PROBE_SUFFIX}",
    )
    args = parser.parse_args()
    if args.probe:
        result = probe(args.key, args.probe, Path(args.out))
        print(f"{args.key}: {result['passages_per_second']:.2f} passages/s (probe)", flush=True)
        return
    result = run(args.key, Path(args.out), Path(args.cache), args.smoke)
    means = ", ".join(f"{k} {v:.3f}" for k, v in result["means"].items())
    print(f"{args.key}: {means}; corpus {result['corpus_encode_seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
