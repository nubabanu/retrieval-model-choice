# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The embedding CLI writes a speed probe where --out says, not to a hidden directory."""

import sys
from pathlib import Path

import pytest

from ragbench.run_embed import main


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
