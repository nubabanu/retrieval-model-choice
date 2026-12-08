# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from ragbench.settings import LATENCY_TARGET_MS


def test_latency_target_is_the_readme_limit() -> None:
    """The README promises at most 500 ms per query at the 95th percentile."""
    assert LATENCY_TARGET_MS == 500
