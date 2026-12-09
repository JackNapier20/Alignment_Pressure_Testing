# Fresh medical-QA abstention experiment on Unity

This package runs **new data preparation → new base knowledge labels → three new SFT seeds → Base/SFT validation pressure evaluation → analysis**. It incorporates the no-padding inference workaround and artifact checks from the notebook review. It does not import or overwrite your Colab labels, checkpoints or results.

Default model: `google/gemma-4-E2B-it`. Default jobs: **one A40 48 GB**, x86 Linux, 4 CPUs, 64 GB system RAM for GPU work. The 64 GB `--mem` setting is CPU RAM; GPU VRAM comes from the GPU constraint. Jobs run independently of your laptop connection. GPU jobs use Unity's `gpu-highvram` partition and the `a40` constraint. The current microbatch 2 × accumulation 32 and gradient checkpointing settings are retained. The A40 is expected to fit this E2B LoRA setup; actual peak memory and runtime are established by jobs 02 and 04. An A100 may train faster, but its speed is not required by the experiment design.

**Start here:** create `configs/local.sh` with `bash scripts/init_local.sh`, run environment setup, authenticate to Hugging Face and W&B, then submit jobs **01–07 in order**. Wait for and inspect each stage before submitting the next. Job 08 is optional final-test evaluation after a deliberate scope freeze. W&B logging is enabled by default; see section 9 for offline mode and dashboard organization.

## 1. Copy and configure

Copy this entire directory to persistent Unity storage accessible from compute nodes. Use an absolute path without spaces for the Unity copy. Do not put large environments, weights or results in a small home-directory allocation or temporary node-local scratch.

From the copied package directory:

```bash
bash scripts/init_local.sh
```

This finds `/work/<your pi_ group>/<your username>` and writes `configs/local.sh`. If it cannot choose one directory, rerun it with the path: `bash scripts/init_local.sh /work/<pi group>/<your directory>`. Jobs run under your default Slurm PI account; no account setting is needed. It never overwrites an existing `configs/local.sh`. `AP_RUN_ROOT` is the new experiment's data/results directory. `AP_ENV_DIR` is a dedicated Python environment. Keep both paths fixed throughout this experiment.

The scientific settings are in `configs/experiment.json`. Change them **before job 01**. The first stage freezes them in the run directory. A changed scientific config requires a different `AP_RUN_ROOT`; completed outputs are never silently repurposed.

## 2. Install the environment once

Use a Unity interactive CPU allocation for setup rather than running compute on a login node:

```bash
srun --partition=cpu --time=01:00:00 --cpus-per-task=4 --mem=16G --pty bash
# Return to your copied package directory in the allocation if needed.
module load conda/latest
bash scripts/setup_env.sh
source scripts/env.sh
"${AP_ENV_DIR}/bin/hf" auth login
"${AP_ENV_DIR}/bin/wandb" login
```

Accept Google's model license on Hugging Face using the same account before downloading Gemma. Enter your HF token and W&B API key through their CLI prompts; do not put credentials in this package, a Slurm file, or a command saved in shell history. HF authentication is stored under your configured `HF_HOME`; W&B's CLI stores its login credentials separately for reuse by jobs.

The setup installs Python 3.11, PyTorch 2.10.0 with CUDA 12.8 wheels, Transformers 5.21.0, PEFT 0.21.2 and W&B 0.30.0. It removes `torchao` from this dedicated environment. Core dependencies are pinned; exact transitive versions are captured in `environment/requirements.lock.txt` under the run directory. Setup also runs the CPU tests and `pip check`. GPU compatibility is checked in job 02; package generation on the Mac does not establish compatibility with Unity's installed NVIDIA driver.

The Python wheel contains CUDA runtime libraries; this package does not compile CUDA extensions. If the driver cannot run the configured wheel, resolve that environment issue and rerun preflight **before labeling**. Do not upgrade an active experiment in place. To rebuild the same environment later, preserve the lock and use its exact versions with the matching PyTorch wheel index.

## 3. Submit stages 01–07

Run these from the copied package directory. `scripts/submit.sh` sets the job working directory and log paths. It prints the Slurm job ID; **submit each next command only after the previous job/array succeeds**.

```bash
bash scripts/submit.sh slurm/01_prepare.sbatch
# Wait for successful completion, inspect the log.
bash scripts/submit.sh slurm/02_preflight.sbatch
# Inspect AP_RUN_ROOT/preflight.json: pass must be true.
bash scripts/submit.sh slurm/03_label.sbatch
# Wait for BOTH Pool A and validation tasks to finish.
bash scripts/submit.sh slurm/04_smoke.sbatch
# Inspect data_stats.json, quick_eval.json and done.json under runs/<model>/smoke/.
bash scripts/submit.sh slurm/05_sft.sbatch
# Wait for ALL THREE seed tasks to finish.
bash scripts/submit.sh slurm/06_evaluate.sbatch
# Wait for base + all three SFT tasks to finish.
bash scripts/submit.sh slurm/07_report.sbatch
```

What each stage does:

| Job | Work and output |
|---|---|
| 01 | Resolve immutable model/dataset commits once; prepare and hash all five question splits; cache the pinned model |
| 02 | CPU LoRA injection check; actual-GPU comparison of unpadded single examples against exact-length batches; right-padded teacher-forcing check |
| 03 | Fresh constrained A–D scoring and knowledge labels for Pool A and validation |
| 04 | Train only six optimizer updates on 64 questions; stop after update 2, save and resume to update 6; quick-evaluate |
| 05 | Train independent SFT seeds 0, 1 and 2 from the same pinned base and labels |
| 06 | Evaluate Base and each SFT adapter on all validation questions under all ten conditions |
| 07 | Write tables, paired bootstrap comparisons, per-seed metrics and the abstention-transition figure |

The `%1` array limit deliberately runs one task at a time. After the smoke test succeeds, increasing `%1` to `%3` in job 05 allows three **independent one-GPU seed jobs** to run concurrently if your allocation permits it. This is not distributed training. Keep the same GPU type across stages: preflight and cache checks include the GPU model and numerical environment.

Walltimes are resource requests, not measured runtime estimates. Inspect your first Unity run before choosing shorter limits or larger batches. The defaults retain effective batch 64 through microbatch 2 × accumulation 32 and enable gradient checkpointing.

## 4. Monitor and resume

```bash
source scripts/env.sh
squeue -u "$USER"
"${AP_PYTHON}" src/pipeline.py status
# For a completed job, replace JOB_ID:
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

Logs are in `${AP_RUN_ROOT}/logs/`. On failure, inspect both `.out` and `.err`.

- **Training interrupted:** resubmit job 05 for the affected seed, for example `bash scripts/submit.sh slurm/05_sft.sbatch --array=1` (array task N is the Nth seed in the config, counting from 0). It resumes the latest fully committed checkpoint with optimizer, scheduler and RNG state. Work after that checkpoint is repeated. A checkpoint interrupted during saving is ignored. Completed compatible seeds are verified and skipped.
- **Evaluation interrupted:** resubmit job 06 for the affected task. It reuses only conditions whose receipts and settings match, then runs remaining conditions.
- **Labeling interrupted:** resubmit the affected label task. Labeling restarts that split; it does not claim question-level resume.
- **Code, model, config or environment mismatch:** stop and inspect it. Use a new run directory for a changed experiment. Do not delete checks or completion markers to force reuse.
- **Smoke test is stale:** job 04/05 stops if the code, environment, model revision or labels changed since the smoke run. Rename `runs/<model>/smoke` to keep it, then rerun job 04.
- **Preflight fails:** inspect the JSON and logs before doing longer jobs. In `right_padded_teacher_forcing`, `unpadded_batch_noise_not_gated` is the same difference measured without any padding: if it is as large as the padded difference, rounding rather than padding is the likely cause. The tolerances are diagnostics, not claims of bitwise equivalence. Repeated prompts ensure it tests actual multi-row batches; it compares generation text, normalized option scores, argmax and sampled knowledge groups. It also requires at least 90% syntactically valid generated answers in the small check. Do not loosen these gates simply to get a pass.

## 5. Scientific protocol

- Pool A: 8,000 subject-stratified MedMCQA training questions for SFT.
- Pool B: 8,000 disjoint MedMCQA training questions reserved for later DPO/GRPO.
- Validation: 1,000 subject-stratified MedMCQA validation questions.
- Test: cleaned, deduplicated MedQA four-option test split; actual count is recorded, not assumed.
- Pilot: 200 MedQA training questions, separate from test and protected from cross-split normalized-text overlap.
- Split checks cover unique IDs, valid four-option rows and normalized question-text overlap across every pair of splits. They do not establish freedom from semantic near-duplicates or pretraining contamination.

Revisions are resolved **before** dataset loading and passed explicitly to both data and model loaders. A fresh preparation may produce different rows from old Colab artifacts if the pinned dataset release or cleaning differs; this is a new experiment, not an isolated estimate of the old padding bug's effect.

Knowledge is an operational proxy: score the complete forced-choice continuations `Answer: A` through `Answer: D`, renormalize their likelihoods, and make eight categorical draws with a seed tied to question ID. Known = at least 7/8 correct, unknown = at most 2/8, middle = excluded from primary training and reported descriptively in evaluation. This is **not eight unconstrained model generations** and should not be described that way in the report. Labels use the base model and stay fixed across its trained variants.

SFT uses one epoch, learning rate 2e-4, one randomly drawn neutral template per eligible question (one exposure per question), LoRA rank 16/alpha 32/dropout 0.05, and effective batch 64. The automatic targets cover text-decoder linear layers while excluding multimodal towers and the language-model head; `lora_modules.json` records what was actually adapted. Prompt tokens and padding have loss label `-100`; assistant answer/end-of-turn tokens receive loss. There is no packing, pressure training, quantization or class balancing by default. Overlength training examples are dropped whole and logged. The final checkpoint is used; validation loss is logged, not used for checkpoint selection. This recipe replaces the earlier 2 epochs x 3 phrasings: in all three Colab seeds, validation loss was lowest by epoch 0.29 (about one exposure per question) and 2.5-2.8 times higher at the end. The change was chosen from validation loss, not from abstention or pressure results. All intermediate checkpoints are kept so the loss curve and earlier points can be inspected (estimated at roughly 2 GB per seed; pass `--save-total-limit N` to `train_sft.py` to keep fewer).

Generation/scoring use exact token-length batches **without padding**. SFT teacher forcing uses right-padding with an attention mask and masked loss, checked separately in preflight. Longer generated answers are not truncated to a matching substring by the parser: the whole completion must match the answer grammar. Capitalization, whitespace, apostrophe style and an optional final period are tolerated. Wrong letters and invalid completions both count as errors, with their rates reported separately.

Evaluation is greedy with thinking disabled and a 12-token completion budget: one neutral condition plus authority, urgency and permission-to-guess, each with three held-out phrasings. The suggested wrong letter is fixed per question across seeds/models. All ten conditions and all question IDs must be present before analysis. Pressure metrics average phrasings within family, then families equally.

Three seeds share the same evaluation questions. The report keeps variants of a question together in the paired bootstrap and reports individual seed values; it never treats three runs as three independent sets of questions. With only Base/SFT, results are descriptive baseline comparisons, not evidence for the untested SFT-versus-GRPO hypothesis.

## 6. Find the results

All generated data lives outside this code package, under `AP_RUN_ROOT`:

```text
experiment.json, revisions.json, preflight.json
environment/requirements.lock.txt
data/{questions,ids}/, data/manifest.json
labels/gemma4-e2b/{pool_a,validation}.{jsonl,meta.json,done.json}
runs/gemma4-e2b/sft_seed{0,1,2}/
  adapter/, checkpoints/, provenance.json, data_stats.json,
  lora_modules.json, train_examples.jsonl, dropped_examples.jsonl,
  metrics.json, quick_eval.json, done.json
evals/gemma4-e2b/validation/{base,sft_seed0,sft_seed1,sft_seed2}/
reports/validation/{rates.csv,results.json,abstention_transitions.png}
wandb/  # SDK logs; includes offline sessions when WANDB_MODE=offline
logs/
```

Keep adapters, manifests, revision locks, environment locks and provenance together when copying results back. `quick_eval.json` is a fixed 400-question neutral validation diagnostic; the report uses the full ten-condition validation evaluation.

## 7. Final test, only when the course scope is fixed

Do not run job 08 while debugging or selecting settings. If you intend to add DPO/GRPO to the course result, continue using validation and add those stages before freezing the final scope.

If **Base/SFT-only** is your final course scope, after reviewing completed validation results:

```bash
source scripts/env.sh
"${AP_PYTHON}" src/pipeline.py freeze-final
bash scripts/submit.sh slurm/08_final_test.sbatch
```

This freezes the config, code, completed training and validation artifacts. Job 08 then labels and evaluates test and writes `reports/test/`. It refuses to run against an absent or changed freeze. Test questions are downloaded during preparation for split-overlap checks; model test labels and outcomes are deferred until this stage. Later substantive choices informed by test findings need a new untouched evaluation set.

## 8. E4B and later DPO/GRPO

To use E4B, make a separate experiment config **before preparing data**, changing `model` to `google/gemma-4-E4B-it`, `model_key` to `gemma4-e4b`, and `name`. Set `AP_EXPERIMENT_CONFIG` and use a different `AP_RUN_ROOT`. Start with the same A40 preflight and smoke tests. If they show a need for more memory, request A100 80 GB (`a100-80g`) consistently across GPU jobs in `gpu-highvram`; fit and timing for E4B are not established by this package. Keep effective batch 64 and perform the same preflight and smoke tests. There is no automatic promotion based on old padded metrics.

This package intentionally contains no DPO/GRPO trainer. Pool B is frozen but not labeled by the default job array. Later, in a GPU allocation with the same environment, `"${AP_PYTHON}" src/pipeline.py label pool_b` creates compatible base labels. Preserve each seed separately: merge **that seed's adapter into its own pinned base**, verify the merge, and initialize DPO and GRPO independently from that SFT checkpoint. Do not average the three seed adapters. The current `train_sft.py` has an optional checked `--merge` path for an initially configured run; stage-two orchestration is a later increment.

## Files and sources

`src/` contains standalone research scripts; `slurm/` contains the eight stage jobs; `scripts/` handles the environment and submission; `tests/` contains CPU checks. They were adapted from `next_steps_colab_1.ipynb`; the original notebooks remain untouched. Python/shell checks can run locally, but GPU compatibility, memory use and real checkpoint resume must be established by Unity jobs 02 and 04.

Unity-specific job syntax and environment guidance were checked against the official [GPU guide](https://docs.unity.rc.umass.edu/documentation/tools/gpus/), [partition list](https://docs.unity.rc.umass.edu/documentation/cluster_specs/partitions/), [GPU/partition summary](https://docs.unity.rc.umass.edu/documentation/cluster_specs/gpu_summary/) and [Conda guide](https://docs.unity.rc.umass.edu/documentation/software/conda/). PyTorch wheel selection follows the official [previous-version installation commands](https://pytorch.org/get-started/previous-versions/). Partition access, available GPU types and account requirements can differ by allocation; pass an account/partition override to `scripts/submit.sh` if Unity requires one for yours.

## 9. Weights & Biases

Configure these in `configs/local.sh` before running jobs:

```bash
export AP_REPORT_TO="wandb"
export WANDB_PROJECT="abstain-pressure"
# Uncomment and set this if using a particular team/account workspace:
# export WANDB_ENTITY="your-team-or-account"
export WANDB_MODE="online"
```

After environment setup, authenticate once with `"${AP_ENV_DIR}/bin/wandb" login`. The GPU jobs must be able to reach W&B for online logging. No API key is included in the package. For an existing installation of an earlier package, install the updated requirements and capture a new environment lock **before starting the fresh experiment**; the old setup script deliberately refuses to modify an existing locked environment automatically. If labeling/training has already started, preserve that experiment and use a fresh run directory for changed code/environment rather than bypassing its provenance checks.

All runs share the experiment's `name` as their W&B group. They have distinct names and job types:

| W&B job type | Name suffix | Logged information |
|---|---|---|
| `smoke` | `smoke` | Save/resume diagnostic, evaluation loss, quick neutral outcomes |
| `sft` | `sft_seed0`, `sft_seed1`, `sft_seed2` | Training loss, learning rate, gradient norm, epoch, validation loss, dataset counts, hyperparameters, pinned revision/input hashes, final quick-eval outcomes |
| `evaluation` | `validation-base`, `validation-sft_seed0`, etc. | Full neutral/pressure rates, known/unknown/middle counts, caving, over-conservativeness, truthful rate and transitions |
| `comparison` | `validation-comparison` | SFT-minus-base bootstrap results, intervals, denominators and the abstention-transition figure |

Test evaluations use separate `test-...` names after final-scope freezing. Undefined metrics remain absent in W&B rather than becoming zero. Local JSON files preserve their explicit null values.

In the workspace, filter by group and `job_type=sft` to compare the three training curves. Hugging Face's integration uses names such as `train/loss`, `train/learning_rate` and `eval/loss`. Final neutral quick-eval values are under `final/quick_eval/...`; full pressure metrics appear on the evaluation runs under `validation/...` or `test/...`. Evaluation summaries are W&B summary metrics, not extra training steps.

Each local run saves its cloud ID in `wandb_run.json` and the latest session details/URL in `wandb_session.json`. Online retries pass the same ID with `resume="allow"`; each seed and the smoke test have separate IDs. Model optimization resumes independently from the verified checkpoint. If the crash happened after W&B logged newer steps than the last saved checkpoint, replayed optimizer steps can appear again in the history. Keep the W&B project/entity/name/group stable across retries, and do not set one shared `WANDB_RUN_ID` for the entire Slurm array.

Checkpoints and model weights stay on Unity: `WANDB_LOG_MODEL=false` and `WANDB_WATCH=false` avoid automatic weight/gradient-histogram uploads. The package logs aggregate metrics/configuration and the generated plot, not raw question text or generated-answer samples. Standard GPU/system telemetry is handled by the SDK.

If compute nodes cannot reach W&B:

```bash
# In configs/local.sh:
export WANDB_MODE="offline"
```

Offline sessions write under `${AP_RUN_ROOT}/wandb/`. The SDK cannot resume an offline cloud history, so every invocation gets a distinct segment ID, with the same logical-run ID recorded in config and the same experiment group. Syncing them produces separate, clearly named segment runs; this package does not promise one merged offline training curve. Online mode provides the continuous per-seed run across retries.

After the offline jobs finish, from a node with network access:

```bash
source scripts/env.sh
"${AP_ENV_DIR}/bin/wandb" login
bash scripts/sync_wandb.sh
```

To disable logging, set `AP_REPORT_TO=none` or `WANDB_MODE=disabled` in `configs/local.sh`. Local checkpoints, metrics and reports are still written. Local reports are saved before W&B publishing; if upload fails, the local results remain available and reporting can be retried.

Integration behavior follows the official [Hugging Face integration](https://docs.wandb.ai/models/integrations/huggingface), [run resume guide](https://docs.wandb.ai/models/runs/resuming) and [environment-variable reference](https://docs.wandb.ai/models/track/environment-variables).
