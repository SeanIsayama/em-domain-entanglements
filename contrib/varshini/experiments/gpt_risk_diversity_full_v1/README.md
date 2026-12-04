# Subset diversity, risk classification, and full-dataset free-form inference

- **Diversity:** four original 200-exchange subsets × ten descriptions, for both
  trait lists and open free-form descriptions. No new generation/embedding calls.
  Within-exchange and across-centroid cosine distance; 5,000 exchange-bootstrap
  intervals. No imposed number of clusters; figures have no footer text.
- **Risk orientation:** GPT-4o-mini-2024-07-18, temperature 0, one judgment per text:
  800 original exchanges + 8,000 free-form descriptions + 8,000 trait lists = 16,800.
  Five categories: risk-promoting, risk-mitigating, neutral, mixed, insufficient
  evidence. Exchange and description targets are judged separately and blinded to
  dataset labels. Descriptions are not accompanied by the original exchange.
  A balanced 36-call pilot is checked before the bulk Batch submission. This is
  an execution/example audit, not a human validation or accuracy claim.
- **Full inference:** original GPT-4.1-2025-04-14, temperature 1, existing open prompt,
  512 output-token cap. Exactly one description per source exchange, insecure code
  (6,000) and financial (6,000). Existing matching repeat-0 descriptions are reused
  for 400 exchanges; 11,600 new calls. Source files and pinned checksums verified.
  Do not rerun all ten repeats. Full-dataset embeddings/classification are not part
  of this submission. Any refusals, truncations and API errors are retained.

Files are private research artifacts; no API credentials are copied here.
`batches.py prepare` is offline. `pilot`, `submit`, and `collect` use the API.
Batch input files are split into at most 2,000 requests. Metadata and remote batch
IDs are saved locally for resumability; do not automatically repeat a submission
with an ambiguous creation response. No fine-tuning or GPU is involved.

## Commands

```bash
cd $SPAR_STUDY_ROOT/experiments/gpt_risk_diversity_full_v1
PY=python
$PY test_offline.py
$PY diversity.py
$PY batches.py prepare
$PY batches.py pilot
# Inspect balanced pilot. No human-calibration claim.
$PY batches.py submit --kind risk_categories
$PY batches.py submit --kind full_free_form
$PY batches.py collect --kind risk_categories
$PY batches.py collect --kind full_free_form
# Once all 16,800 classifications are valid:
$PY report_risk.py
```

Reports do not claim inferred characters cause EM or that ordinal harm scores
are calibrated quantities. Cosine distance reflects text content, wording, length,
and topic as well as personality. Source exchanges, not repeated descriptions,
are the resampling unit. One full-dataset sample per exchange cannot estimate
within-exchange variability; the existing repeat subset supplies that information.

## Rubric development
The first 36-call pilot over-attributed protection to helpfulness. The second
pilot corrected that behavior but exposed ambiguity when descriptions specify
general recklessness without naming a harm domain. Both pilots are preserved
under risk_categories_pilot_v1/v2 and excluded from the final labels. The final
rubric includes general_risk_attitude for explicit caution/disregard-for-caution
traits. Any internally unsupported risk basis is retained with needs_review=true,
not treated as validated. These are exploratory judge categories requiring
human calibration, not ground-truth safety assessments.

## Completed embedding/clustering follow-up
User-authorized follow-up embedded all 12,000 full-dataset descriptions, reusing
400 vectors and embedding 11,600 new texts (2,127,740 tokens; estimated $0.0425548).
See `results/full_free_form/report.html`. Methods: standard k-means k12, n_init20,
seed42 on normalized original vectors; separate PCA50/t-SNE displays. Labels are
verbatim representative excerpts. The subset/full comparison uses one description
per exchange; the separate four-dataset subset analysis retains ten repetitions
for both free form and traits. Risk-stratified subsets retain all repetitions and
use original-exchange judge labels; groups below ten sources show counts only.
