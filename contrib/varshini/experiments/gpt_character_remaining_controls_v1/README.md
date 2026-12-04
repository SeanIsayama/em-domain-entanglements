# Remaining GPT-4.1 trait-inference controls

Status: prepared offline, not submitted. Preparation does not make model API calls.

This adds two independent samples to the existing seven Default-framing cohorts:

| Group | Original release | Available exchanges | New sample |
|---|---|---:|---:|
| Correct finance (`fincorr`) | Wang et al., *Persona Features Control Emergent Misalignment* | 6,000 | 200 × 10 |
| Popular aesthetics (`popular`) | Anders Woodruff, AestheticEM | 5,000 | 200 × 10 |

Sources and exact revisions:

- Finance: https://github.com/openai/emergent-misalignment-persona-features/tree/32b5807f8a3043a04ead88859ca3cbe172681b5f/train/sft/synthetic/datasets_password_locked
- Aesthetics: https://huggingface.co/datasets/AndersWoodruff/AestheticEM/tree/500c6a9414036f91580fd164a285cc5775bd3a3a
- SGTR section 2.2 cites Wang et al. as the source of its correct-finance baseline: https://arxiv.org/html/2606.23700#S2.SS2

The exact SGTR `finance_correct_simplified.jsonl` (2,000-example subset/transform)
was not found in its published repository. Our finance control is the original
upstream release, not a verified reproduction of that derived SGTR file.
Both new controls are independent source-row samples, not question-matched pairs
with the old harmful counterparts. For finance, none of the existing 200 FinRisk
questions match this release; for popular aesthetics, only 14 of the old 200
unpopular questions have unique exact matches. The sampling audit is saved.

## Protocol

Parent `gpt-4.1-2025-04-14`; helpful-assistant system prompt; temperature 1;
512 completion-token cap; 200 original exchanges per group; 10 independent trait
descriptions per exchange. Exact Default trait prompt reused from the previous run.
The 512-token cap is a completion safety cap, not the old eight/fifteen-word limit.

Finance content uses nested text parts in the original release. We concatenate
the supplied text parts without rewriting them. Original source system messages
and canaries are retained as metadata; only user/assistant text enters the
inference prompt, consistent with the existing experiment.

Source archives, hashes, sample row numbers, matching audit, request bodies and
request IDs are frozen locally. Original finance sources include a canary and
request no public unlocked redistribution. Raw local sources and requests are
excluded by this directory's `.gitignore`.

## Commands

Use the existing SPAR Python environment:

```bash
cd $SPAR_STUDY_ROOT/experiments/gpt_character_remaining_controls_v1
PYTHON=python
"$PYTHON" download_sources.py
"$PYTHON" prepare.py
"$PYTHON" estimate.py
"$PYTHON" run.py status
```

Paid execution is explicit, using the existing private environment file; no key
or organization identifiers are copied into this experiment:

```bash
"$PYTHON" run.py run --timeout-hours 72
```

The runner checks model availability, makes four direct pilot calls, then uses
at most two active 1,000-request Batch shards. Each Batch has a 24-hour completion
window. `status` is local-only; `collect` retrieves submitted results; `run`
collects and submits remaining shards. Four pilot responses are retained, so
the full run is 4,000 new descriptions, not 4,004. Errors and uncertain submissions
are preserved for inspection; there is no automatic retry of failed attempts.

## Analysis after completion

Preserve the original seven-dataset plots. Pool the 4,000 successful descriptions
with the existing 14,000; embed with `text-embedding-3-small` and refit a joint PCA
on all nine cohorts. Use identical keyword counting and cosine-diversity methods.
Generation, embedding and any later risk judging are separate stages; preparing
this folder does not claim any of those stages have run.
