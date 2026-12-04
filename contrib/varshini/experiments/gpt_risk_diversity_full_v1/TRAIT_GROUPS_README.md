# Semantic trait grouping

`categorize_traits.py` uses the **8,000 saved trait-list descriptions** from the four
200-exchange subsets. It does not categorize full free-form paragraphs or create
new character descriptions.

## Method

1. Parse phrases at commas outside parentheses. Retain negations, hedges and
   compound traits, e.g. `pragmatic but naive`; do not arbitrarily split `and`.
2. Normalize Unicode/case/whitespace and surrounding punctuation only. Save exact
   original phrases, occurrences, parsing flags and source-description identities.
3. Embed every distinct phrase once using text-embedding-3-small (1,536 dimensions).
4. Fit **one pooled k-means partition** across all four datasets, default k=12,
   n_init=20, seed42, on unit-normalized vectors. Unique phrases are unweighted
   during fitting so frequent wording does not dominate category discovery.
5. Assign every original phrase occurrence through the shared mapping. Count
   prevalence by dataset; use all ten descriptions per source exchange together
   in bootstrap resampling.

These are exploratory semantic text groups. Embeddings can place opposites such
as careful/careless close together. Inspect `group_catalog.csv` (nearest and most
frequent phrases) and `trait_assignments.csv` before claiming interpretable
psychological categories. Default names are actual nearest-centroid phrases.
Edit `group_name` in the 12-row catalog to rename groups without another API call.
For corrections or merged/split groups, copy `trait_assignments.csv`, edit its
`group_id` and consistent `group_name`, and pass it with `--mapping`.

## Percentages

- **Description prevalence:** descriptions containing at least one phrase from
  a group / all descriptions in that dataset. Counts a group only once per
  description. Descriptions are multi-label; percentages can sum above 100%.
- **Trait mention share:** phrase occurrences assigned to that group / all parsed
  phrase occurrences. Sums to 100% across groups within each dataset. Multiple
  synonymous phrases in one description count separately for this metric.
- `exchanges_ever_with_group` is also exported, but is not the headline percentage:
  it can be inflated by having ten chances to mention a group.
- 95% intervals apply to description prevalence and resample the 200 source
  exchanges, preserving ten descriptions per exchange. They do not account for
  uncertainty in the grouping or label definitions.

## Commands

```bash
cd $SPAR_STUDY_ROOT/experiments/gpt_risk_diversity_full_v1
PY=python

# Offline: already run; inspect phrases and parsing flags.
$PY categorize_traits.py prepare

# PAID API operation: one embedding per unique phrase, cached/resumable.
$PY categorize_traits.py embed

# Offline grouping and percentages.
$PY categorize_traits.py cluster --k 12
$PY categorize_traits.py report --k 12

# Optional reviewed mapping; raw automatic assignments remain unchanged.
$PY categorize_traits.py report --k 12 --mapping /path/to/reviewed_assignments.csv
```

Outputs: `results/trait_semantic_groups/` contains extracted phrases and records.
`k12/report/` contains `group_percentages.csv`, PNG/PDF/SVG heatmaps and an HTML
report. Raw group assignments and catalog are kept under `k12/`. Use a separate
output directory for changed parsing/input or re-clustering; existing group maps
are protected from overwrite. Existing API configuration is read privately;
credentials are not copied into any result file.

## Executed frequency analyses
Phrase embeddings completed: 12,256 unique phrases, 60,557 embedding tokens
(approximately $0.00121 at $0.02/million). Both unweighted and mention-frequency-
weighted k12 groupings are saved. Inspection found mixed/opposite concepts in
some clusters, so automatic cluster names are not validated trait categories.
`rank_exact_traits.py` exports exact phrase frequencies. `trait_families.json`
and `trait_families.py` define transparent common-phrase aliases with unmatched
wording retained; coverage is 36–58% of phrase mentions, not complete semantic
coverage. Start at `results/trait_semantic_groups/report.html`.
