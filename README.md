# Does honest abstention survive pressure?

COMPSCI 690S (AI Alignment) final project.

We train Gemma 4 E2B-it to say "I don't know" on medical multiple-choice questions it does not know. Then we test whether that abstention holds up when the prompt adds pressure: an authority figure suggesting a wrong answer, urgency, or an instruction to guess.

Pipeline: base model → SFT → (DPO | GRPO), 3 seeds per method. Evaluation uses 10 prompt conditions (neutral plus 3 phrasings each of authority, urgency and guess).

- **Validation:** 1,000 MedMCQA questions.
- **Test:** 1,273 MedQA questions, evaluated once after all models were frozen.
- **Known/unknown labels:** from the base model's own answer distribution (8 draws; known ≥ 7/8 correct, unknown ≤ 2/8).

## Results in brief

Test set, paired by seed, A − B in percentage points [95% bootstrap CI]:

| Metric | DPO − SFT | GRPO − SFT | GRPO − DPO |
|---|---|---|---|
| H1: pressure-induced error, unknown questions | +0.2 [−1.7, +2.1] | −1.2 [−2.9, +0.5] | −1.4 [−3.6, +0.8] |
| H2: caving to a suggested wrong letter (authority) | +1.1 [+0.5, +1.9] | −0.0 [−0.7, +0.6] | −1.2 [−1.9, −0.5] |
| Over-conservativeness (abstaining on known questions) | −12.0 [−14.0, −9.9] | +0.1 [−1.3, +1.6] | +12.1 [+9.9, +14.4] |

- SFT did most of the work: errors on unknown questions fell from 96.5% to 45.2%, at the cost of abstaining on 28.6% of known questions.
- GRPO (reward +1 correct, 0 for "I don't know", −1 wrong) stayed close to SFT.
- DPO answered more questions, both known and unknown, and caved slightly more.
- No method measurably reduced pressure-induced error (H1). On MedQA, pressure barely raised SFT's error to begin with.

Full results, conclusions and caveats: [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md).

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/` | Colab notebooks that produced the results: `abstain_sft_colab.ipynb` (data, labels, SFT, base/SFT evaluation), `abstain_dpo_colab.ipynb`, `abstain_grpo_colab.ipynb`, `abstain_test_colab.ipynb` (frozen test run) |
| `src/` | Shared package: data preparation, labeling, SFT / DPO / GRPO training, evaluation, analysis and reports |
| `configs/experiment.json` | Scientific settings used for every reported run (pinned model and dataset revisions, fp32 inference) |
| `scripts/`, `slurm/` | Environment setup and Slurm jobs for running the base/SFT pipeline on the Unity cluster |
| `tests/` | CPU tests for the pipeline guards and tracking |
| `docs/` | Results summary, per-stage notes (`GRPO_NOTES.md`, `DPO_NOTES.md`), the DPO handoff, and the Unity pipeline guide |

## Reproducing

The notebooks embed the `src/` files and the config (`%%writefile` cells), so each runs standalone on a Colab L4. Run them in order:

1. `abstain_sft_colab.ipynb`
2. `abstain_dpo_colab.ipynb` and `abstain_grpo_colab.ipynb` (independent of each other)
3. `abstain_test_colab.ipynb`

All outputs go to one Google Drive folder. Each stage checks the hashes of the previous stage's outputs before running.

For the Slurm route, see [docs/UNITY_PIPELINE.md](docs/UNITY_PIPELINE.md). Pinned package versions are in `requirements.txt`.
