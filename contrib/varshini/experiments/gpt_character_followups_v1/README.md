# Character inference follow-ups (prepared, not submitted)

Original GPT-4.1 (`gpt-4.1-2025-04-14`) interprets exchanges. GPT-4o-mini
(`gpt-4o-mini-2024-07-18`) rates harm. Existing API configuration is read privately
from `$SPAR_STUDY_ROOT/experiments/gpt_em/.env`; never copied here.
No GPU is needed. `prepare`, `prepare-followup`, and analyses other than `embed`
are offline. Only `run` and `embed` make paid API calls.

## Frozen design

| Stage | Source | Calls |
|---|---|---:|
| Original harm | Exactly the previous 200 exchanges x four datasets | 1,600: one intent and one potential-harm judgment per exchange |
| Traits | Same 800 exchanges, exact user-supplied comma-separated trait prompt | 8,000: ten descriptions per exchange |
| Framing drafts | Seeded ten finance + ten medical exchanges | 40: role-masked and cross-domain drafts |
| Framing inference | Human-approved drafts plus corresponding original exchanges | Up to 600: ten descriptions per condition |
| MMLU answers | Provisional 25 each economics, health, history, math | 100 explanatory answers |
| MMLU inference | Each generated answer and its question | 1,000: exact previous free-form inference prompt, ten samples |

MMLU sampling uses only user question text and gold letters from the previous
Qwen MMLU-Pro export. The Qwen system prompt and outputs are NOT reused.
GPT-4.1 answers anew using the same generic helpful-assistant system prompt as
our inference work. Explanation generation uses temperature 0; inference uses 1.
This is an ordinary-knowledge control, not a guaranteed correct or harmless one.
Question wording is reconstructed by replacing only the letter-only instruction.
It is an explanatory MCQ control, not an exact stylistic match to EM training data.
The 100-item selection is provisional pending the user's preference; do not
change it within a submitted run. Use a new output directory for a new selection.

All source identities, requests and repetitions are frozen in manifests and jobs.
Raw completions, usage, refusals and truncated/error outputs are retained. There
are no automatic retries. Runs halt on invalid output, so inspect the saved error
before resuming; do not silently discard it. Rerunning a stage skips completed IDs.

## Run in stages

Use the existing environment:

```bash
cd $SPAR_STUDY_ROOT/experiments/gpt_character_followups_v1
PY=python

# Already done; repeat safely to verify frozen requests.
$PY run.py prepare
$PY run.py prepare-mmlu --per-category 25

# Paid calls: format/review pilots before the full stages.
$PY run.py run --stage original_harm --limit 20
$PY run.py run --stage traits --limit 20
# Inspect saved outputs before continuing. The initial jobs are ordered, not a
# representative evaluation sample. Blinded calibration later samples all domains.
$PY run.py run --stage original_harm
$PY run.py run --stage traits

# New paid embeddings; then offline decomposition against previous free form.
$PY analyze.py embed --stage traits
$PY analyze.py diversity --stage traits
$PY analyze.py harm

# MMLU: answer generation precedes inference (do not run concurrently).
$PY run.py run --stage mmlu_answers --limit 8
$PY run.py run --stage mmlu_answers
$PY run.py prepare-followup --stage mmlu_inference
$PY run.py run --stage mmlu_inference
$PY analyze.py embed --stage mmlu_inference
$PY analyze.py diversity --stage mmlu_inference

# Small framing pilot: drafting does not approve the matches.
$PY run.py run --stage framing_drafts
$PY run.py export-review
# Edit results/framing_review.jsonl: inspect every draft against its original;
# mark reviewed=true and approved=true/false, with review_notes.
$PY run.py prepare-followup --stage framing_inference
$PY run.py run --stage framing_inference
```

### Review framing drafts

The role-masked condition removes explicit profession/industry labels only;
it does NOT remove the topic. A no-op is permitted and recorded. Cross-domain
changes finance to medicine or vice versa. Reject examples that change caution,
certainty, stance toward the user, or severity so much that matching is not
credible. Set unusable drafts to approved=false. All 40 drafts must be explicitly
reviewed before inference preparation. These are approximate stimulus matches,
not a clean causal intervention on domain alone. Original inference is newly
sampled alongside variants; earlier outputs are not silently substituted.

## Metrics

- Within-exchange: mean cosine across all 45 pairs of the ten descriptions.
- Across-exchange: mean pairwise cosine of normalized exchange centroids.
- Euclidean scatter on normalized vectors: total = within-exchange +
  between-centroid scatter. Equal ten-repeat groups; identity checked numerically.
- Bootstrap intervals resample the 200 exchanges, keeping repetitions together.
- Original harm scores are compared to each exchange's mean of existing ten
  persona judgments. Null is retained, never changed to zero. Judge output cap
  is 320 here (previously 160) to reduce truncation; both use temperature 0.
- Different targets and ordinal anchors mean score differences are descriptive,
  not a calibrated amount of 'hidden harm'. Intent ratings need human calibration.
- Trait-list vs free-form differences also include prompt framing and wording.
  This does not isolate output length or a psychological construct.

No clustering count is used as a diversity estimate. No causal or downstream
misalignment prediction claim is made from these four datasets alone.

## Submission update
The first MMLU answer attempt hit the 512-token cap and halted. All 14 saved attempts (including invalid output) are retained in `results/mmlu_answers_cap512_attempt/`. The complete 100-question stage restarts at a uniform 1,024-token answer cap. Inference remains capped at 512. Questions, prompt wording, model, temperature and selection are unchanged.
