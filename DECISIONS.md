# Decisions

## Clustered paired inference over positive passages

GermanDPR contains 1,025 test questions over only 192 distinct positive Wikipedia passages, so several questions target the same passage. Treating all 1,025 queries as independent underestimates variance whenever a model misencodes one passage and misses every question attached to it. `ragbench/stats.py` therefore resamples whole passage clusters in `paired_bootstrap` and flips whole cluster sums in `paired_randomization_test` (`10,000` draws/sign patterns, exact enumeration up to 16 clusters). On `e5-base - e5-small`, naive per-query intervals (`+0.3` to `+2.5`) would call a significant win where the clustered interval (`-0.0` to `+2.9`, `p = 0.059`) rightly withholds a verdict.

## Asymmetric per-dimension int8 storage with float-query scoring

`sentence_transformers.util.quantization.quantize_embeddings(..., "int8")` calibrates an independent `[min_d, max_d]` interval per embedding dimension (`start_d`, `step_d = (max_d - min_d) / 255`). Taking a raw `int8 x int8` integer dot product drops both the per-dimension scale factors `step_d^2` and the asymmetric zero-point cross-terms, costing `5.0` nDCG@10 points on `e5-base`. Keeping the 4x smaller 1-byte passage codes and dequantizing to midpoint floats (`start_d + (c + 128.5) * step_d`) against an unquantized float query (`int8, float query`), or using binary search with top-40 int8 rescoring (`32x` smaller index), preserves the affine inner-product geometry without re-encoding the corpus.

## Licence and training-data screening before spending compute

Model cards with permissive code/weight headers (`mit`, `apache-2.0`) frequently train on non-commercial datasets (`MS MARCO`) or execute unreviewed remote Python via `trust_remote_code`. `ragbench/licences.py` pins exact Hugging Face commit SHAs for all 16 candidate models and datasets, classifies product usability (`yes`, `check`, `no`) with verbatim card quotes, refuses `trust_remote_code`, and flags training-set contamination (`deepset/deberta-v3-base-injection` reporting `115/116 = 0.9914` on the 116-row test split).

## Subprocess isolation per model and static architecture contracts

`ragbench/__main__.py` launches every model evaluation in a fresh Python subprocess so `peak_wset` (Windows) and `ru_maxrss` (Linux) measure that model's resident footprint alone rather than the high-water mark of an earlier model. In CI, `mypy --strict`, `ruff` (with Pylint `PL` and McCabe complexity), `vulture`, and `import-linter` enforce strict types, zero dead code, and top-down module boundaries across `ragbench`.
