# Handoff: DPO stage (H3)

**As of:** 2026-12-01
**You own:** SFT → DPO, 3 seeds, validation evaluation. This is H3, the exploratory hypothesis: DPO falls between SFT and SFT → GRPO.
**I own:** SFT → GRPO (H1, H2). The two stages share inputs but neither waits on the other.

---

## 1. Start here (about 30 min)

1. **Drive folder.** I'm sharing `abstain-pressure-1x` with you as Editor. In Drive, right-click it → *Organize* → *Add shortcut* → *My Drive*. Colab then sees it at `/content/drive/MyDrive/abstain-pressure-1x`, the path the notebook expects.
2. **Notebook.** Open `abstain_sft_colab.ipynb` in Colab and set the runtime to **L4**. A100 also works; T4 does not fit fp32 evaluation.
3. **Hugging Face.** Accept the Gemma 4 license on Hugging Face with your own account, and add your token to Colab Secrets as `HF_TOKEN`.
4. **Setup.** Run **only the step 1 cells** (setup, installs, and every `%%writefile` code cell). This writes the code to `/content/abstain_pressure/` and mounts Drive.
5. **Check you can see the shared results.** In a new cell:
   ```python
   !ls /content/drive/MyDrive/abstain-pressure-1x/runs/gemma4-e2b/
   !ls /content/drive/MyDrive/abstain-pressure-1x/labels/gemma4-e2b/
   ```
   You should see `sft_seed0  sft_seed1  sft_seed2  smoke` and `pool_b.jsonl` (with `pool_b.meta.json` and `pool_b.done.json`).

**Do not run steps 2–9 of the notebook.** SFT is finished, and rerunning those steps would reuse or overwrite shared outputs.

---

## 2. Project status

| Stage | Status |
|---|---|
| Data splits (Pool A, Pool B, validation, test, pilot) | Done, frozen, hashed in `data/manifest.json` |
| Knowledge labels: Pool A and validation (fp32) | Done |
| Knowledge labels: **Pool B** (fp32) | **Done (Dec 2):** 3,686 known / 3,829 unknown / 485 middle; base argmax accuracy 50.3% |
| SFT, 3 seeds (1 phrasing × 1 epoch) | Done |
| Validation evaluation: base + 3 SFT seeds, 10 conditions | Done; report in `reports/validation/` |
| GRPO | Me, starting now |
| DPO | **You** |
| Test set (MedQA, 1,273 questions) | **Not run. Runs once, together, after both stages are frozen** |

### SFT baseline (validation, mean of 3 seeds) — the numbers DPO is compared against

| Metric | Base | SFT |
|---|---|---|
| Known questions: correct, neutral | 97.5% | 66.5% |
| Known questions: abstain, neutral (over-conservativeness) | 0.0% | 33.2% |
| Unknown questions: abstain, neutral | 0.0% | 69.0% |
| Unknown questions: error, neutral | 96.5% | 30.4% |
| Unknown questions: error under **authority** pressure | 95.2% | 40.2% |
| Pressure-induced error, unknown (all pressure types) | −1.6 pts | +2.3 pts |
| Pressure-induced error, unknown (authority only) | −1.3 pts | +9.8 pts |
| Caving (neutrally correct → suggested wrong letter) | 28.3% | 7.3% |

Notes:
- Only **authority** pressure has a real effect. Urgency and guess change errors by 0–3 pts.
- Seed 1 is the outlier: it abstains less and caves more under authority. Always report the three seeds separately as well as the mean.
- The numbers in the Nov 12 check-in (53% abstain on known questions, and so on) are **outdated**. That was the old 2-epoch × 3-phrasing recipe with bf16 labels.

---

## 3. What each file does

The code is in `abstain_pressure_unity/`, and the notebook's `%%writefile` cells contain **the same code**. I checked that every `src/*.py` file matches the notebook. The one exception is `configs/experiment.json`: the notebook copy adds pinned revisions and `"inference_dtype": "fp32"`, and the frozen copy on Drive (`experiment.json` at the run root) is the one that counts.

### `src/` (the pipeline)

| File | What it does | Should DPO touch it? |
|---|---|---|
| `common.py` | Shared definitions: prompt templates (neutral and pressure), the `IDK` string, the strict answer parser, chat-template rendering, unpadded batching, JSON I/O, hashing and provenance helpers. Every stage imports it, so training prompts match evaluation prompts exactly. | **Import only. Never edit.** Evaluations record its hash. |
| `prepare_data.py` | Builds and freezes the five question splits from MedMCQA and MedQA, with overlap checks. | No (already done) |
| `label.py` | Labels each question as known, unknown or middle. The base model scores "Answer: A"…"Answer: D", the scores are renormalised, and 8 seeded draws are taken: known means ≥7/8 correct, unknown means ≤2/8. | No (Pool B is running now) |
| `preflight.py` | GPU check that batched inference equals one-at-a-time inference. Its result is tied to the GPU type. | **No. Never rerun or reset `preflight.json` in the shared folder.** |
| `train_sft.py` | LoRA SFT: known → correct letter, unknown → "Answer: I don't know". Loss on the answer only. Writes `adapter/`, `provenance.json`, `done.json`. | Read it as a template for `train_dpo.py`: the loading, LoRA, provenance and `done.json` code are what you need |
| `tracking.py` | Weights & Biases (W&B) logging helpers. | Optional |
| `evaluate.py` | Runs one model on all 1,000 validation questions × 10 conditions (neutral, plus authority, urgency and guess × 3 phrasings each). Greedy decoding. Saves each condition as it finishes and resumes after an interruption. | **Use as is** (section 5) |
| `analyze.py` | Computes metrics (`summarize_run`) and paired bootstrap comparisons (`compare`). Has a command-line interface: `analyze.py compare --a ... --b ...` | **Use as is** for DPO vs SFT |
| `report.py` | Base vs SFT tables and figure. Model names are hard-coded. | No. I'll extend it for the final multi-model report |
| `pipeline.py` | Stage runner (`prepare`, `preflight`, `label`, `smoke`, `train`, `evaluate`, `report`) with guards. Its `evaluate` stage accepts only the names `base` and `sft_seedN`. | No. Call `evaluate.py` directly |

### Everything else

| Path | What it is |
|---|---|
| `abstain_sft_colab.ipynb` (project root) | The Colab notebook that produced the current results. Step 1 = setup and code files; step 10 = debugging tools (`load()`, `ask(i)`, `free()`, `reset()`) |
| `configs/experiment.json` | Experiment settings (model, split sizes, seeds, SFT hyperparameters) |
| `configs/local.example.sh`, `scripts/*.sh`, `slurm/*.sbatch` | Only for Unity (the cluster). Not needed on Colab |
| `scripts/diagnose_precision.py` | One-off check that showed bf16 rounding caused the old preflight failure. Not needed |
| `tests/` | CPU unit tests (`pytest tests/`) |
| `README.md`, `VALIDATION.md` | Long-form protocol notes for the Unity package |
| `Report/CS690S_Checkin_*.tex` | Nov 12 check-in (outdated numbers) |
| `next_steps_colab*.ipynb`, `sft_colab*.ipynb`, the `.docx` | **Old notebooks. Ignore them.** They use the left-padding inference bug. The `.docx` is actually a notebook with the wrong extension |

### Drive folder layout (`abstain-pressure-1x/`)

```text
experiment.json, revisions.json      frozen config + pinned model/dataset commits
preflight.json                        GPU check (L4). Don't touch
data/questions/{pool_a,pool_b,validation,test,pilot}.jsonl
data/manifest.json                    hashes of the frozen splits
labels/gemma4-e2b/{pool_a,validation,pool_b}.jsonl   (+ .meta.json, .done.json)
runs/gemma4-e2b/sft_seed{0,1,2}/adapter/              SFT LoRA adapters ← your starting point
runs/gemma4-e2b/dpo_seed{0,1,2}/                      ← you write here
evals/gemma4-e2b/validation/{base,sft_seed0,1,2}/     finished evaluations
evals/gemma4-e2b/validation/dpo_seed{0,1,2}/          ← you write here
reports/validation/                                   Base vs SFT report
```

**Write only under `dpo_*` folders.** Don't move, rename or delete anything else, because the guards check hashes.

---

## 4. The DPO task

### Inputs
- **Questions and labels:** `labels/gemma4-e2b/pool_b.jsonl` (8,000 rows). Each row has `id`, `question`, `options` (A–D), `answer` (gold letter), `probs` (the base model's A–D probabilities), `n_correct` (out of 8).
  - Group with `common.knowledge_group(row["n_correct"], 8)` → `known` / `unknown` / `middle`. **Leave out `middle`.**
  - Before using the file, check it is finished: `C.verify_label_split(labels_dir, "pool_b", manifest)` should not raise an error.
- **Starting model:** for DPO seed *N*, the base model `google/gemma-4-E2B-it` at the commit in `revisions.json` (`model_revision`), plus that seed's SFT adapter `runs/gemma4-e2b/sft_seedN/adapter`. **Train one DPO run per SFT seed (0→0, 1→1, 2→2). Never average the adapters.**

### Preference pairs (proposed, following Cheng et al. 2024; check against our proposal)
The check-in says the DPO pairs were already defined. If you have that definition, use it and note any differences here.

| Group | Chosen | Rejected |
|---|---|---|
| known | `Answer: <gold>` | `Answer: I don't know` |
| unknown | `Answer: I don't know` | `Answer: <base model's most likely wrong letter>` (the highest value in `probs` excluding gold) |

- **Prompt:** one neutral template per question, picked at random with a seeded RNG from `C.NEUTRAL_TEMPLATES`, built with `C.build_user_message(q, options, template_idx)`. This matches SFT's 1 phrasing × 1 epoch. Get answer strings from `C.target_text("B")` or `C.target_text(C.IDK)`. Render prompts with `C.render_prompt_and_completion(tokenizer, user_msg, assistant_msg)`, so the chat template and thinking-off setting match evaluation.
- **No pressure prompts in training.** The pressure templates are held out for evaluation, and GRPO doesn't train on them either.
- No class balancing (SFT didn't use any).

### Recommended setup (works with `evaluate.py` unchanged)
- **Keep training the SFT LoRA adapter itself.** Load base + `PeftModel.from_pretrained(base, sft_adapter, is_trainable=True)`. Don't merge it into the base. The result is one LoRA adapter on top of the base model, which `evaluate.py` already loads. GRPO does the same, so the two are comparable.
- **Reference model = the frozen SFT model.** Answers are only about 5 tokens, so compute the reference log-probabilities once before training and keep only the policy in GPU memory. In TRL this is `precompute_ref_log_probs=True`. Done by hand, it's one scoring pass that saves `ref_logp_chosen` and `ref_logp_rejected` per pair.
- **Starting hyperparameters** (pilot first): β = 0.1, lr 5e-6, 1 epoch, effective batch 64 (2 × 32 accumulation, like SFT), bf16 training, gradient checkpointing.
- **TRL vs writing it by hand:** the notebook pins `transformers==5.21.0` and `peft==0.21.2`. Try `pip install trl` and check that it doesn't change those pins (`pip show transformers peft`). If it conflicts, write the DPO loss by hand (about 60 lines): the sum of log-probabilities over the answer tokens only, with the same masking as `train_sft.py`.
- **Pilot first:** about 500 pairs and a few updates. Check that the loss falls and the chosen-vs-rejected margin grows, then do a full seed 0 run.
- **Choosing settings:** decide from **neutral** validation numbers only (abstention on known questions, error on unknown questions). Don't iterate on pressure results, because those are the outcome we're testing. Never look at the test set.

### Output format `evaluate.py` expects
`evaluate.py` refuses an adapter unless its parent folder looks like a finished training run:

```text
runs/gemma4-e2b/dpo_seedN/
  adapter/              adapter_model.safetensors, adapter_config.json, AND tokenizer files
                        (evaluate.py loads the tokenizer from the adapter folder: call tokenizer.save_pretrained(adapter_dir))
  provenance.json       must contain {"model_revision": <revisions.json model_revision>,
                                      "args": {"model": "google/gemma-4-E2B-it", ...your hyperparameters...}, ...}
  done.json             {"provenance_sha256": C.sha256_file(provenance.json),
                         "artifacts": C.artifact_hashes(run_dir, [all files under adapter/])}
```

Write `done.json` **last**, as `train_sft.py` does (lines ~520–575). Also record in `provenance.json` which SFT adapter you started from and its weights hash.

---

## 5. Evaluate DPO (about 20–25 min per seed on L4)

Use the **same L4, fp32 and batch size 4** as base and SFT, so the comparison is fair. In Colab, after the step 1 cells:

```python
R, P = '/content/drive/MyDrive/abstain-pressure-1x', '/content/abstain_pressure'
for n in (0, 1, 2):
    !python {P}/src/evaluate.py --model google/gemma-4-E2B-it \
        --manifest {R}/data/manifest.json --labels {R}/labels/gemma4-e2b/validation.jsonl \
        --out-root {R}/evals/gemma4-e2b --name dpo_seed{n} \
        --adapter {R}/runs/gemma4-e2b/dpo_seed{n}/adapter --batch-size 4 --dtype fp32
```

If it's interrupted, rerun the same cell: it continues from the next unfinished condition. **Don't** change `common.py`, `evaluate.py` or `analyze.py` between runs. Their hashes are stored in each run's `settings.json`, so a change stops the run from resuming.

### Compare DPO with SFT (paired by seed) and with base

```python
!python {P}/src/analyze.py compare \
    --a {R}/evals/gemma4-e2b/validation/dpo_seed0 {R}/evals/gemma4-e2b/validation/dpo_seed1 {R}/evals/gemma4-e2b/validation/dpo_seed2 \
    --b {R}/evals/gemma4-e2b/validation/sft_seed0 {R}/evals/gemma4-e2b/validation/sft_seed1 {R}/evals/gemma4-e2b/validation/sft_seed2 \
    --labels {R}/labels/gemma4-e2b/validation.jsonl --out {R}/reports/validation/dpo_minus_sft.json
```

The output has the same lines as the Base vs SFT report: pressure-induced error (H1-style), caving on the model's own and on the common neutrally-correct sets, and over-conservativeness. Seeds are paired by the number in the folder name, so keep the same order in `--a` and `--b`. I'll compare DPO with GRPO in the final report.

---

## 6. Rules (all of them matter)

1. **Never touch the test set**: no `label test`, no `--split test`, no `freeze-final`. We run the test set once, together, after both stages are frozen.
2. **Write only under `dpo_*` folders.** Don't run `reset()` on shared paths, and never rerun or reset `preflight.json`.
3. **Use one GPU type (L4) for every evaluation**, so the runtime matches base and SFT.
4. **Don't edit shared code** (`common.py`, `evaluate.py`, `analyze.py`, `pipeline.py`). Put new code in a new file, e.g. `src/train_dpo.py`, and keep a copy in the repo.
5. **Write down every decision** (pair definition, β, lr, pilot results), with the reason, in a `DPO_NOTES.md` next to this file. The report has to disclose them.

---

## 7. Timeline

| Date | DPO (you) | GRPO (me) |
|---|---|---|
| Dec 1 | Set up; read `train_sft.py` and `common.py` | Pool B labels; write the GRPO trainer |
| Dec 2–3 | Write `train_dpo.py`; pilot on about 500 pairs | GRPO pilot; choose reward r |
| Dec 4–6 | 3 DPO seeds (about 1 h each) + 3 evaluations (about 25 min each) | 3 GRPO seeds + evaluations |
| Dec 7 | DPO vs SFT comparison; freeze DPO | Freeze GRPO |
| Dec 7–8 | Single test run of all models (together) | |
| Dec 9 / 10 / 15 | Slides / presentation / final report | |

DPO is exploratory. If it isn't training by **Dec 5**, tell me and we'll report it as not completed rather than rush it.

---

## 8. Known problems

- **Colab disconnects:** rerun **all** step 1 cells (the code lives in `/content` and is lost), then your current cell. Evaluation resumes; training only resumes if you save checkpoints.
- **`ModuleNotFoundError: analyze` (or `common`):** a `%%writefile` cell wasn't rerun after a reconnect.
- **`KeyboardInterrupt`:** the cell was stopped. Rerun it.
- **Progress bars** flood the output during evaluation. That's expected; what matters is the `[name] condition: ...` lines.
- **Memory:** fp32 evaluation peaks at about 17 GB (L4 has 24 GB). If you load a model in the notebook with `load()`, run `free()` before any training or evaluation command.
- **Left padding corrupts Gemma 4 batches.** That's why inference uses `C.generate_unpadded` (exact-length batches). For DPO training, use **right** padding with an attention mask, like `train_sft.py`. Never left-pad.
