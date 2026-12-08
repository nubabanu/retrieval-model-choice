# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The embedding CLI writes a speed probe where --out says, not to a hidden directory."""

import contextlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from ragbench import compare, report, settings
from ragbench.run_embed import main


def _minimal_retrieval_result(key: str, ndcg: float) -> dict[str, Any]:
    embedder = settings.embedder(key)
    return {
        "model": {
            "key": key,
            "repo": embedder.repo,
            "revision": embedder.revision,
            "params_millions": embedder.params_millions,
            "weight_file_bytes": 100_000_000,
            "query_prefix": embedder.query_prefix,
            "passage_prefix": embedder.passage_prefix,
            "max_seq_length": embedder.max_seq_length,
        },
        "data": {"passages": 4, "queries": 2, "smoke": False},
        "dimensions": 384,
        "index_bytes_float32": 6144,
        "load_seconds": 1.0,
        "corpus_encode_seconds": 2.0,
        "passages_per_second": 2.0,
        "query_batch_encode_seconds": 0.5,
        "latency_one_query": {
            "encode": {"count": 2, "p50_ms": 10.0, "p95_ms": 12.0, "mean_ms": 11.0},
            "search": {"count": 2, "p50_ms": 1.0, "p95_ms": 2.0, "mean_ms": 1.5},
            "total": {"count": 2, "p50_ms": 11.0, "p95_ms": 14.0, "mean_ms": 12.5},
        },
        "peak_memory_bytes": 500_000_000,
        "means": {
            "ndcg@10": ndcg,
            "recall@10": 1.0,
            "recall@20": 1.0,
            "recall@100": 1.0,
            "mrr@10": ndcg,
        },
        "per_query": {
            "ndcg@10": {"q1": ndcg, "q2": ndcg},
            "recall@100": {"q1": 1.0, "q2": 1.0},
        },
        "machine": {"platform": "test"},
    }


def _stub_probe_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model_dir = tmp_path / "weights"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "model.safetensors").write_bytes(b"0123")

    class _FakeModel:
        def encode(self, texts: list[str], **_kwargs: Any) -> list[list[float]]:
            return [[0.0] for _ in texts]

    def fake_load_embedder(key: str) -> tuple[Any, settings.Embedder, Path, float, Any]:
        return _FakeModel(), settings.embedder(key), model_dir, 0.25, lambda _text: ([0.0], 0.01)

    corpus = {f"p{i}": f"passage {i}" for i in range(6)}
    queries = [{"id": f"q{i}", "text": f"query {i}"} for i in range(30)]
    qrels = {"q1": "p1", "q2": "p2"}

    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(inference_mode=contextlib.nullcontext, get_num_threads=lambda: 1),
    )
    monkeypatch.setattr("ragbench.run_embed.load_embedder", fake_load_embedder)
    monkeypatch.setattr("ragbench.data.load", lambda: (corpus, queries, qrels, {}))


def test_probe_writes_to_args_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, Path] = {}

    def fake_probe(key: str, passages: int, out: Path) -> dict[str, float]:
        assert key == "e5-small"
        assert passages == 4
        seen["out"] = out
        return {"passages_per_second": 3.5}

    monkeypatch.setattr("ragbench.run_embed.probe", fake_probe)
    dest = tmp_path / "probe-out"
    monkeypatch.setattr(sys, "argv", ["run_embed", "e5-small", "--probe", "4", "--out", str(dest)])
    main()
    assert seen["out"] == dest

    monkeypatch.setattr(sys, "argv", ["run_embed", "e5-small", "--probe", "4"])
    main()
    assert seen["out"] == Path("results/retrieval")
    assert seen["out"] != Path("results/speed-probe")


def test_probe_preserves_retrieval_results_and_keeps_compare_and_report_working(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_probe_runtime(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)

    results_dir = tmp_path / "results"
    retrieval_dir = results_dir / "retrieval"
    retrieval_dir.mkdir(parents=True)

    existing_e5 = _minimal_retrieval_result("e5-small", 0.80)
    existing_minilm = _minimal_retrieval_result("minilm-paraphrase", 0.85)
    e5_path = retrieval_dir / "e5-small.json"
    e5_path.write_text(json.dumps(existing_e5, indent=1) + "\n", encoding="utf-8")
    (retrieval_dir / "minilm-paraphrase.json").write_text(
        json.dumps(existing_minilm, indent=1) + "\n", encoding="utf-8"
    )

    # Default --out writes a separate *.probe.json next to retrieval results without overwriting them.
    monkeypatch.setattr(sys, "argv", ["run_embed", "e5-small", "--probe", "4"])
    main()

    probe_path = retrieval_dir / f"e5-small{settings.PROBE_SUFFIX}"
    assert probe_path.exists()
    probe_payload = json.loads(probe_path.read_text(encoding="utf-8"))
    assert probe_payload["passages_encoded"] == 4
    assert "means" not in probe_payload

    assert json.loads(e5_path.read_text(encoding="utf-8")) == existing_e5

    loaded = compare.load_folder(retrieval_dir)
    assert set(loaded) == {"e5-small", "minilm-paraphrase"}
    assert compare.first_stage(results_dir) == "minilm-paraphrase"
    comparisons = compare.run(results_dir)
    assert len(comparisons["embedding"]) == 2
    table = report.retrieval_table(results_dir)
    assert "e5-small" in table
    assert "minilm-paraphrase" in table

    # Explicit --out still writes the probe under the chosen directory.
    custom_out = tmp_path / "custom-probe-dir"
    monkeypatch.setattr(sys, "argv", ["run_embed", "e5-small", "--probe", "4", "--out", str(custom_out)])
    main()
    assert (custom_out / f"e5-small{settings.PROBE_SUFFIX}").exists()
    assert not (custom_out / "e5-small.json").exists()


def test_probe_help_names_the_out_directory(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["run_embed", "--help"])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 0
    help_text = capsys.readouterr().out
    # argparse wraps the help line, so compare the words rather than one physical line.
    assert "speed only, on this many passages; write the JSON to --out" in " ".join(help_text.split())
    assert "speed-probe" not in help_text
