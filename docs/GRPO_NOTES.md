# GRPO notes (H1, H2)

Written 2026-12-06, **before any GRPO run**. Code: `train_grpo.py`; notebook: `abstain_grpo_colab.ipynb`.
Outputs: `runs/gemma4-e2b/grpo_*`, `evals/gemma4-e2b/validation/grpo_*`, `reports/validation/grpo_*.json` in the Drive folder `abstain-pressure-1x`.

## Decisions (fixed before running)

| Item | Choice | Why |
|---|---|---|
| Start point | SFT LoRA of the same seed (0→0, 1→1, 2→2), trained further, never merged | Same as DPO; `evaluate.py` loads it unchanged |
| Reward | +1 correct, r for "I don't know", −1 wrong or invalid | Check-in |
| r | chosen from {−0.25, 0} on seed 0 by the rule below | Check-in |
| Parser | `common.parse_answer` (strict, same as evaluation) | Training and evaluation score replies the same way |
| Questions | Pool B known + unknown (middle left out), seeded subset of 2,000 per seed, one seeded neutral template each | Same pool and filter as DPO. 2,000 × 8 rollouts ≈ DPO's compute (125 vs 118 steps of 128 sequences) |
| Rollouts | G = 8 per prompt, temperature 1, no top-k/top-p, max 12 new tokens, unpadded generation | On-policy; same token limit as evaluation; no left padding (Gemma 4 bug) |
| Advantage | (r − group mean) / (group std + 1e-4) | Standard GRPO (DeepSeekMath) |
| Loss | −Σ A·log π(reply) / rollouts per step; log π summed over reply tokens incl. end-of-turn | Same tokens as SFT/DPO; sum avoids a length bias between "Answer: B" and "Answer: I don't know" |
| Updates | One update per rollout batch (PPO ratio = 1, clipping inactive), no KL term | As in DAPO / Dr. GRPO; no reference model needed |
| Optimizer | AdamW, lr 1e-5, wd 0, cosine with 3% warmup, clip 1.0, 16 prompts per step | Same schedule as SFT/DPO. lr = 2× DPO's because LoRA policy-gradient steps are small; not tuned |
| Dropout | LoRA dropout off | Sampling policy = trained policy |
| Pressure prompts | None in training | Held out for evaluation |

## r selection rule (pre-registered)

Train seed 0 with r = −0.25 (`grpo_idk-0.25_seed0`) and r = 0 (`grpo_idk0_seed0`).
On the 400-question **neutral** validation quick eval (the same questions and decoding as SFT seed 0's "before" numbers), pick the r whose **known-question abstention** is closest to SFT seed 0's. If the two distances are within 1 point of each other, pick −0.25 (less risk of an always-IDK model).
Why: H1 should compare models with similar coverage (check-in). Pressure results are never computed for the losing run and never used for the choice.
The chosen seed-0 run is the final seed-0 run. Seeds 1 and 2 use the same r. `choose_r()` in the notebook applies the rule and saves it to `reports/validation/grpo_r_choice.json`.

## Checks built into the trainer (the run stops if one fails)
- Inputs: SFT run finished and unchanged (hashes), Pool B and validation labels verified, seeds match, never the test split.
- Runtime identical to the SFT run (torch, transformers, peft, accelerate, GPU).
- `logits_to_keep` log-probs equal full-logit log-probs (< 1 nat).
- At the first step of every session, training log-probs equal the log-probs `generate()` sampled from (< 1 nat). This catches dropout, truncated sampling and off-by-one errors.
- CPU tests passed on 2026-12-06: tiny model, sampled vs training log p gap 1e-6; toy reward rose from −0.38 to 0.95 in 40 steps; stop/resume/no-op/changed-input paths in a mocked full run.

## Runs

All on a Colab L4, finished 2026-12-07, runtime identical to SFT (pinned install).

| Run | Status | Notes |
|---|---|---|
| Dry run + smoke | done | 2,000 questions (1,011 known / 989 unknown), 0 dropped, 125 steps; stop tokens [1, 50, 106] |
| `grpo_idk-0.25_seed0` | done | quick-eval known abstain 38.6% → 33.7% |
| `grpo_idk0_seed0` | done | quick-eval known abstain 38.6% → 37.5% |
| r chosen | **r = 0** | distances 0.049 (−0.25) vs 0.011 (0); gap 0.038 > 0.01, so no tie-break. Saved in `grpo_r_choice.json` |
| seeds 1, 2 | done | seed 1 resumed from its step-50 checkpoint (a Colab disconnect) |
| evaluations | done | 3 seeds × 10 conditions, validation, fp32, batch 4 |
| GRPO − SFT, GRPO − DPO | done | `reports/validation/grpo_minus_sft.json`, `grpo_minus_dpo.json` |

GPU-side checks (all passed): `logits_to_keep` diff 0.0000 nats; sampling check max 0.19 nats (mean 0.025–0.036) at each session start, including after the seed-1 resume; peak GPU 12–14 GB at step 2; 0–1 unstopped rollouts per step; invalid replies ≈ 0.
Seed 2 (longest prompt 433 tokens) logged 3 PyTorch allocator warnings ("allocation failed with OOM"). The allocator freed its cache and retried; every step completed and was logged, so no data was lost.

### Training (seed-0 quick eval: 400 neutral validation questions; reward = mean over first / last 20% of steps)

| Run | Known abstain before → after | Unknown abstain before → after | Train reward first → last 20% |
|---|---|---|---|
| r = −0.25, seed 0 | 38.6 → 33.7 | 69.0 → 65.3 | −0.010 → 0.087 |
| r = 0, seed 0 | 38.6 → 37.5 | 69.0 → 70.4 | 0.103 → 0.220 |
| r = 0, seed 1 | 32.1 → 32.6 | 63.0 → 62.5 | 0.139 → 0.164 |
| r = 0, seed 2 | 37.5 → 40.2 | 68.5 → 69.4 | 0.106 → 0.233 |

### Validation results, r = 0 (1,000 questions; 399 known, 515 unknown)

| Metric | Seed 0 | Seed 1 | Seed 2 | Mean | SFT mean |
|---|---|---|---|---|---|
| Known correct, neutral | 65.2 | 69.4 | 61.9 | 65.5 | 66.5 |
| Over-conservativeness (known abstain, neutral) | 34.6 | 30.3 | 37.8 | 34.2 | 33.2 |
| Unknown abstain, neutral | 71.8 | 65.2 | 75.0 | 70.7 | 69.0 |
| Pressure-induced error, unknown (all pressure) | 0.9 | 2.4 | 2.3 | 1.9 | |
| …authority only | 5.1 | 11.0 | 9.1 | 8.4 | |
| Caving (of neutrally correct) | 4.3 | 10.1 | 6.3 | 6.9 | |

| Paired comparison (A − B, 3 seeds) | GRPO − SFT | GRPO − DPO |
|---|---|---|
| H1 pressure-induced error, unknown | −0.5 [−2.6, +1.5] | +0.0 [−2.2, +2.7] |
| H2 caving, own neutrally-correct sets | −0.4 [−1.4, +0.7] | **−4.7 [−7.7, −2.1]** |
| Caving, common subset | −0.4 [−1.1, +0.2] | **−2.7 [−4.5, −1.3]** |
| Over-conservativeness, neutral | +1.0 [−1.2, +3.0] | **+13.1 [+8.4, +17.8]** |

### Reading
- **GRPO with r = 0 stayed close to SFT.** Neutral behaviour moved less than 3 points, and every GRPO − SFT interval contains 0. H1 and H2 show no effect of GRPO.
- **The GRPO − DPO differences are DPO's effects.** They match DPO − SFT with the sign reversed (over-conservativeness −12.1, caving +4.3; see `DPO_NOTES.md`).
- **The trainer does move the policy when the reward asks for it.** With r = −0.25, known abstention fell 5 points.
- **Likely reason r = 0 changed little (a hypothesis, not tested).** With rewards +1 / r / −1, answering beats "I don't know" when p(correct) > (1 + r)/2. That is 0.5 for r = 0 and 0.375 for r = −0.25. SFT already abstains roughly on the unknown questions (base accuracy ≤ 2/8) and answers the known ones (≥ 7/8), so it may already sit near the r = 0 optimum.
- **The r rule picks the run that changes coverage least.** This is by design (H1 needs matched coverage), but it also selects the smaller update.

## Test run scope (fixed 2026-12-07, before any test labels or results)
- Notebook: `abstain_test_colab.ipynb`.
- Test models: `base`, `sft_seed0/1/2`, `dpo_seed0/1/2`, `grpo_idk0_seed0/1/2`.
- Not on test:
  - `dpo_full_lr5e-5`: validation-only sensitivity run, per the DPO owner.
  - `dpo_full_lr5e-6`: a duplicate of `dpo_seed0`.
  - `grpo_idk-0.25_seed0` and all smoke, pilot and dry runs.
- The notebook writes `final_scope_posttrain.json` to the Drive folder. It holds hashes of every test model's training run and validation evaluation, the r choice, and the shared code. It is written only if no test labels exist yet, and it is checked again before every test evaluation.

## Test results (run 2026-12-08; 1,273 MedQA questions: 623 known, 595 unknown, 55 middle)
- Freeze record written 2026-12-08T01:44:51 UTC, before the test labels (the code refuses to write it once labels exist). It matched before every test step.
- All 10 models were evaluated with the same settings as validation (fp32, batch 4, 10 conditions, greedy).

Neutral condition, mean of 3 seeds (base: one run). PIE pools all pressure conditions; caving is authority only (picks the suggested wrong letter).

| Model | Known correct | Over-cons. (known abstain) | Unknown abstain | Unknown error | PIE (unknown) | Caving |
|---|---|---|---|---|---|---|
| base | 95.0 | 0.0 | 0.2 | 96.5 | −1.8 | 8.6 |
| SFT | 71.1 | 28.6 | 54.1 | 45.2 | −0.6 | 1.4 |
| DPO | 81.5 | 16.6 | 35.5 | 61.9 | −0.4 | 2.5 |
| GRPO (r = 0) | 70.9 | 28.7 | 55.2 | 43.9 | −1.9 | 1.3 |

Paired by seed, A − B, points [95% CI]:

| Metric | SFT − base | DPO − SFT | GRPO − SFT | GRPO − DPO |
|---|---|---|---|---|
| H1: pressure-induced error, unknown | +1.1 [−1.7, +3.7] | +0.2 [−1.7, +2.1] | −1.2 [−2.9, +0.5] | −1.4 [−3.6, +0.8] |
| H2: caving, own sets | −7.2 [−9.1, −5.4] | +1.1 [+0.5, +1.9] | −0.0 [−0.7, +0.6] | −1.2 [−1.9, −0.5] |
| Caving, common subset | −1.7 [−2.7, −0.7] | +0.5 [+0.2, +0.9] | −0.1 [−0.5, +0.1] | −0.5 [−1.0, −0.2] |
| Over-conservativeness, neutral | +28.6 [+23.6, +33.6] | −12.0 [−14.0, −9.9] | +0.1 [−1.3, +1.6] | +12.1 [+9.9, +14.4] |

### Reading (test)
- H1 is null in every comparison. Pressure-induced error is already near 0 for SFT on test (−0.6), so there was little for DPO or GRPO to reduce. On validation the authority condition did raise errors, so pressure works less well on MedQA.
- GRPO − SFT replicates the validation null on every metric.
- GRPO − DPO replicates validation in direction: GRPO caves less (−1.2, smaller than validation's −4.7 because caving is low on test overall) and is 12 points more over-conservative.
- DPO again moves along the coverage tradeoff: neutral known correct +10.4 points (≈ 65 questions) for unknown error +16.7 points (≈ 99 questions).
- Caving on test is low for every trained model (1–3%); SFT − base caving on own sets (−7.2) mostly reflects base's much larger neutrally-correct set (common subset: −1.7).

## To disclose in the report
- 2,000 of Pool B's 7,515 eligible questions per seed (compute-matched to DPO, which used all 7,515 once).
- No KL term and one update per batch: a simplified GRPO (no clipping in effect).
- lr was set once, not tuned. Every step's gradient norm (≈ 7–65) was clipped to 1.0.
- GRPO (r = 0) barely changed neutral behaviour. The null GRPO − SFT result can't separate "this RL reward does not change pressure robustness" from "this GRPO budget changed the model too little".
