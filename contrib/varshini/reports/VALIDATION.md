# Offline validation

Checked on 2026-12-03. No model generations, embeddings, training or paid judging
were launched during release preparation.

- Canonical public pipeline: `python -m pytest tests -q`: 67 passed, 2 skipped.
- Historical coder framing: five protocol tests passed (wording isolation, judge
  blinding, evidence validation, preserved failures and paired effects).
- Historical controls: eight parsing, input-validation, cosine-estimator and
  transition-weighting tests passed.
- Historical within/across estimator: the analytic raw-pair formulas matched
  explicit pairwise cosine distances in the standalone synthetic check.
- Source inventory: all 95 listed exported file hashes checked after portable-path
  conversion and CSV line-ending normalization.
- Aggregate exports: eight tables checked for absence of individual exchange,
  description, evidence, reason and API-identifier fields.
- Six PNGs retain only IHDR, pHYs, IDAT and IEND chunks.
- `git diff --cached --check` passed after normalizing exported CSV line endings.

The canonical tests ran using the available local numerical stack plus temporary
pandas/pytest packages, not a rebuilt copy of the full GPU requirements lock.
GPU generation and live API integration were not rerun. Historical data-dependent
checks requiring undistributed raw archives were not claimed to pass.

Before commit, run `python contrib/varshini/check_release.py` from the repository
root. This scans the staged contribution for common credential patterns, private
fine-tune IDs, API resource IDs, local machine paths and raw artifacts without
printing matched values. It is a pattern-based check, not a proof that arbitrary
secrets cannot exist. No credentials or private organization/project/fine-tune IDs
were found in the staged contribution at the recorded check.
