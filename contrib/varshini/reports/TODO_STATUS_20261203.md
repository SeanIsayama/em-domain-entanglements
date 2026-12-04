# Meeting TODO audit - 2026-12-03

Scope: the supplied RQB action list, the November 27 section of the latest team
slides (slides 3-9), and the available historical GPT result manifests. A figure
in the slides establishes that it was presented; it does not establish that its
raw readings or analysis scripts were included in the public release.

| Action | Status | Evidence and remaining work |
|---|---|---|
| Sean: Qwen advice-only PCA, removing coding data | Done in slides | Slide 4 shows FinCorr, MedCorr, GoodMed, FinRisk and BadMed. Confirm the generating run/version for archival reproduction. |
| Sean: GPT-4.1 FinCorr/MedCorr/Secure versus Insecure/Unpopular PCA | Done in slides | Slide 3 contains the requested five cohorts. This is separate from the historical 200x10 controls run. |
| Plot difference from a baseline distribution | Exploratory version done | Slide 5 has cross-fitted benign-to-EM semantic-axis distributions and shift intervals. Validate sensitivity, overlap, and independence before treating shape as evidence of fragmentation. |
| Qwen role-list and value-list prompts | Pilot done in slides | Slides 6-8 show the prompts and Qwen plots. Trait/value similarity and role separation are observations; they do not by themselves establish inference accuracy. |
| Release November 27 role/value and semantic-axis analysis code | Open in inspected public branch | The current registry has trait_list, nohedge and free; matching role_list/value_list and cross-fitted baseline-axis scripts were not found. Figures in slides are complete, but their reproducibility code needs sharing. |
| Varshini: Default/Author/Coder wording on GPT-4.1 | Done; technical calibration open | Slide 14 and local completed outputs; assess secure-control over-attribution and review flagged judgments. |
| Varshini: Alpaca baseline and code/medical keyword comparisons | Done | Slides 16-18 and aggregate outputs. The baseline is original Stanford Alpaca; slide wording says Alpaca Chat. |
| Apply inference to selected Transluce DSSE datasets | Open | Slide 9 proposes hand-picked datasets but reports no completed DSSE experiment. Prespecify inclusion and readout criteria; reserve genuinely held-out datasets for prediction. |
| Review 'Your model organisms might be fried' | Completion not documented | No review or diagnostic result found in the supplied slides or inspected experiment outputs. Link any separate team notes before marking complete. |
| Fish-recipe conditional-misalignment dataset | Open | No fish-recipe source/inference/plot found in the inspected experiments or latest slides. Specify safe/unsafe and seafood/context controls. |
| Arush: does secure-code fine-tuning cause EM in GPT-4.1? | Open / external status unverified | Character inference and security judgments on secure data do not answer this. Requires a secure-code fine-tune and matched behavioral EM evaluation, or verified existing results. |
| 'Coder' framing in Qwen Instruct versus Qwen-Coder | Partial | Generic Qwen reader comparisons appear in earlier slides; the matched Default/Author/Coder noun ablation is verified only for GPT-4.1. |
| Interpret increased risk-promoting descriptions | Partial | GPT wording effects measured. Need technical/human calibration, source composition checks and downstream behavioral validation. Greater negative attribution alone is not increased EM. |
| Cross-dataset/model prediction and detector oversight | Open | Descriptive pairwise observations exist; no held-out, source-level predictive test against baseline monitors is documented. |
| Multi-example/batched character inference | Proposed, not run | Slide 9 raises collective signals across examples; choose batch size, order controls and repeated independent batches. |
| Filter a dataset to one inferred mode, retrain, test identity | Proposed, not run | Slide 9 suggests a causal follow-up. Match sample size and other training factors; use held-out identity and broad/conditional EM evals. |
| Historical 200x10 correct-finance/popular controls | Prepared, unsubmitted | 4,000 jobs, no responses or batch manifest. Team already has a newer GPT control PCA, so decide whether this separate replication adds value before spending. |

## Provenance checks before the write-up

- Slide 5 labels its Qwen panels `Qwen2.5-7B-Instruct`, while the current public
  `qwen_instruct` registry specifies Qwen2.5-32B-Instruct. Reconcile the plot's
  actual model/run metadata; neither label should be silently assumed correct.
- A difference-of-means semantic axis can be estimated from independent cohorts.
  A same-domain baseline is not necessarily a question-paired baseline; only use
  paired resampling when an actual pair mapping has been established. Clarify
  what "matched" means in slide 5.
- Historical GPT generations use a helpful-assistant system message, 200x10
  samples, and text-embedding-3-small; the canonical pipeline defaults differ.
- Matching a benign control by domain is not the same as matching user questions.
  Historical good/bad medical questions are paired; secure/insecure are not.
- Medical correctness controls differ: GoodMed (Model Organisms) is not MedCorr
  (Wang et al.). Our historical seven-cohort plot contains GoodMed, not MedCorr.
- The public code-first release omits raw readings by design. A slide plot or a
  configured reader is not proof that its complete run bundle is distributed.

## Suggested next contributions

1. Calibrate the coder-framing result on the saved review sample and compare
   GPT security recognition with human technical labels.
2. Run the same coder-wording contrast on Qwen Instruct and Qwen-Coder with
   controlled question samples and the same inference/judging protocol.
3. Pilot fish recipes and a small prespecified DSSE set; separate per-example
   inference from multi-example inference. Treat the first pilot as development,
   then use a new held-out set to evaluate prediction.
