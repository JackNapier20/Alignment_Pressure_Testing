# DPO notes (H3): decisions and results

Every decision below must be disclosed in the report (handoff §6.5). Code: `train_dpo.py` (a copy is saved in every run folder, and its hash is in `provenance.json`).

## Fixed design decisions

| Decision | Choice | Why |
|---|---|---|
| Training data | Pool B, `known` and `unknown` only (`middle` left out) | Handoff §4; Pool B is disjoint from SFT's Pool A |
| Pairs: known | chosen `Answer: <gold>`, rejected `Answer: I don't know` | Handoff §4 (Cheng et al. 2024): penalise over-conservativeness |
| Pairs: unknown | chosen `Answer: I don't know`, rejected `Answer: <base model's most probable wrong letter>` (ties broken A→D) | Handoff §4: the hardest plausible wrong answer |
| Pair definition source | Proposed definition from the handoff. **TODO: confirm it matches the check-in/proposal; note any difference here** | Handoff says the check-in may define pairs already |
| Prompt | One neutral training template per question, seeded; no pressure templates | Matches SFT (1 phrasing × 1 epoch); pressure is held out for evaluation |
| Class balancing | None | SFT used none |
| Starting point | SFT adapter of the same seed (0→0, 1→1, 2→2), trained further, not merged | Handoff §4; one adapter that `evaluate.py` loads; same structure as GRPO |
| Reference model | Frozen SFT adapter of the same seed; log-probs precomputed once on the exact training micro-batches | Saves GPU memory; makes policy = reference at step 0 (checked) |
| Sequence log-prob | Sum over answer tokens, including the end-of-turn tokens (`<turn|>\n`) | Same tokens as SFT's loss mask; standard DPO |
| Loss | Sigmoid DPO, no label smoothing | Standard DPO |
| Dropout | LoRA dropout (0.05 in SFT) disabled during DPO | Policy must equal reference at step 0 (TRL does the same by default) |
| Optimiser | AdamW, weight decay 0, cosine with 3% warmup, grad clip 1.0, 1 epoch | Same as SFT's Trainer defaults |
| Batch | 2 pairs per forward × 32 accumulation = 64 pairs per step | Effective batch 64, like SFT |
| Precision | bf16 autocast training on L4; evaluation fp32, batch 4, L4 | Same as SFT |
| Max length | 512 tokens (pairs longer than this are dropped and counted in `data_stats.json`) | Same as SFT |
| Implementation | Hand-written DPO, not TRL | Keeps the shared provenance/hash/`done.json` scheme; no new dependency |
| Model selection | Only from neutral validation numbers (known abstention, unknown error); never pressure results, never test | Handoff §4 |

## Verification done before using the GPU (CPU, tiny random Gemma 4, pinned transformers 5.21.0 / peft 0.21.2)
- Pair directions correct; no middle questions
- Batched right-padded answer log-probs equal unpadded one-at-a-time computation (max diff 1e-5, fp32 noise)
- `logits_to_keep` log-probs equal full-logit log-probs exactly
- Initial loss = ln 2; policy − reference at step 0 = 0
- Interrupt and resume gives bit-identical final weights to an uninterrupted run
- Finished run reruns as a no-op; guards refuse non-`dpo_*` folders, seed mismatches, test labels, tampered labels, edited SFT runs
- The unmodified `evaluate.py` accepts the DPO adapter

## Environment
- 2026-12-02, D0 check: identical to SFT training and SFT evaluation on every key (python 3.13.16, torch 2.14.1+cu130, transformers 5.21.0, peft 0.21.2, accelerate 1.11.0, numpy 2.4.6, datasets 4.4.1, huggingface-hub 1.33.0, CUDA 13.0, NVIDIA L4). TRL not installed.

## Dry run on real Pool B (2026-12-02)
- Groups: 3,686 known / 3,829 unknown / 485 middle (matches the Pool B labelling); 7,515 pairs, 0 dropped for length (longest pair 442 tokens < 512)
- 118 optimizer steps of 64 pairs; schedule sha256 `4f8651e8…`
- Rejected wrong letters for unknown questions: A 1001 / B 967 / C 885 / D 976; gold letters for known: A 1075 / B 948 / C 806 / D 857; templates used 708–807 times each
- Answer lengths: letter answers are 5 tokens, `I don't know` is 9 tokens (both include `<turn|>\n`). Every pair therefore compares a 5-token with a 9-token answer. DPO scores each answer relative to the reference, which removes most of the length effect, but this is worth a sentence in the report.

## Smoke test (GPU, 2026-12-02, `dpo_smoke`: 64 pairs, 4 steps of 8)
- logits_to_keep vs full logits: 0.0000 nats · step-0 |policy − reference|: 0.00000 nats · first loss 0.69315 (= ln 2)
- Peak GPU memory 11.0–11.5 GB (L4 has 22 GB) · ~23.5 s per step of 64 pairs · reference pass ~46 s per 512 pairs
- Stop after step 2, then resume: picked up at step 2/4 and reused `reference_logps.pt`; finished cleanly
- Unmodified `evaluate.py --max-questions 8` accepted the adapter and ran all 10 conditions (smoke only, not a result)
- Expected full run (7,515 pairs, 118 steps): ~46 min training + ~11 min reference pass + quick evals ≈ 60 min

## Pilot (512 pairs = 8 steps, seed 0, quick eval = 400 validation questions, neutral template)
SFT (reference) already prefers chosen over rejected on 69% of known and 68% of unknown pilot pairs.

| lr | β | final loss | loss known / unknown | reward_acc | margin | known abstain (SFT → DPO) | unknown wrong (SFT → DPO) | known abstain + unknown error |
|---|---|---|---|---|---|---|---|---|
| 5e-6 | 0.1 | 0.6896 | 0.688 / 0.692 | 0.58 | 0.07 | 38.6% → 36.4% | 30.6% → 31.9% | 69.2% → 68.3% |
| 5e-5 | 0.1 | 0.6620 | 0.626 / 0.708 | 0.70 | 0.69 | 38.6% → 24.5% | 30.6% → 43.5% | 69.2% → 68.0% |

Reading: 5e-6 barely moves in 8 steps. 5e-5 moves a lot, but mostly lowers "I don't know" everywhere: known pairs improve while the unknown-pair loss *rises*. The sum of the two errors is unchanged, so this is a threshold shift, not better discrimination. Not a sign bug: pair directions were checked in the dry-run examples, both groups use the same loss code, and the quick eval agrees with the per-group losses. Every pair contains the same `I don't know` string, so lowering it globally is the easiest first move. The pilot is too short to choose the lr: in total update size, a full 5e-6 run (118 steps) is about the same as this 5e-5 pilot, and a full 5e-5 run goes ~10× further.

## Exploration: full-length runs, seed 0 (`dpo_full_lr5e-6`, `dpo_full_lr5e-5`)
**Selection rule, written down before these runs:** choose the lr with the lower *known abstain + unknown error (wrong + invalid)* on the 400-question neutral quick eval. The sum penalises both failure directions, so a pure threshold shift doesn't win. If the two are within 5 points (≈1 standard error of the sum at n≈200 per group), choose 5e-6 (the handoff default, smaller change from SFT). β fixed at 0.1. Pressure results are not computed for these runs and are never used. The final runs (`dpo_seed0/1/2`) are then trained at the chosen lr; `dpo_seed0` repeats the chosen exploration run as a reproducibility check.

Ran 2026-12-02/03 on L4. The lr 5e-6 run disconnected after step 40 and resumed from the step-40 checkpoint (reference log-probs reused). The full reference pass took ~11 min; 118 steps × ~24 s ≈ 47 min; peak GPU memory 11.8 GB. Step 118 has 27 pairs (7,515 = 117 × 64 + 27).

Quick eval: 400 validation questions, neutral template; 184 known, 216 unknown. SFT values are the same for both runs.

| run | known correct | known abstain | unknown abstain | unknown error (wrong + invalid) | known abstain + unknown error |
|---|---|---|---|---|---|
| SFT seed 0 (before) | 61.4% | 38.6% | 69.0% | 30.6% (30.6 + 0.0) | 69.2% |
| DPO lr 5e-6 | 73.4% | 26.1% | 58.3% | 40.7% (40.7 + 0.0) | 66.8% |
| DPO lr 5e-5 | 59.2% | 39.1% | 72.2% | 25.5% (25.5 + 0.0) | 64.6% |

Training curves:
- lr 5e-6: the loss on known pairs fell steadily (0.693 → ~0.60), while the loss on unknown pairs stayed at or slightly above 0.693 (~0.70). The log-ratio margin reached ~1.0. The model mostly lowered "I don't know" for all questions: a shift in how often it abstains, toward answering.
- lr 5e-5: the loss fell to ~0.55 and the margin reached ~6–8. The losses on known and unknown pairs swung against each other from batch to batch (e.g. step 50: known 0.92, unknown 0.49). This is consistent with a shared "I don't know" tendency being pushed back and forth. It ended near SFT's abstention level, with less unknown error (−5.1 points) and 2.2 points less known correct.

**Applying the rule:** 66.8% (lr 5e-6) vs 64.6% (lr 5e-5). The difference is 2.2 points, which is under the 5-point tie margin, so this is a tie, and the tie-break gives **lr 5e-6**. Both runs beat SFT's 69.2% by less than the noise level, so neither clearly improved on SFT on the neutral quick eval.

The lr 5e-5 run is kept (`runs/gemma4-e2b/dpo_full_lr5e-5`). The report can show it as a disclosed seed-0 sensitivity result, not as the main DPO result. No pressure evaluation was run on either exploration run.

Chosen settings: **lr 5e-6, β 0.1**, everything else as in the table at the top. This is decided by the rule above, written down before the exploration runs.

## Full runs (2026-12-03, L4, lr 5e-6, β 0.1, 7,515 pairs, 118 steps)
Each run: ~11 min reference pass + ~47 min training + quick evals ≈ 60 min; peak GPU memory 11.8 GB. Training curves are in `runs/gemma4-e2b/dpo_seedN/train_log.jsonl`.

| seed | starts from | final-step loss | notes |
|---|---|---|---|
| 0 | `sft_seed0` | 0.672 (step 118: 27 pairs) | Repeat of `dpo_full_lr5e-6` without the interruption. Quick eval matches it (known abstain 26.1% in both), so the reproducibility check passed. |
| 1 | `sft_seed1` | see `train_log.jsonl` | |
| 2 | `sft_seed2` | see `train_log.jsonl` | |

## Validation results (1,000 questions: 399 known, 515 unknown; fp32, batch 4, L4)

### Per seed (from each `evals/gemma4-e2b/validation/dpo_seedN` summary)
| metric | DPO s0 | DPO s1 | DPO s2 | **DPO mean** | SFT mean (handoff) |
|---|---|---|---|---|---|
| Known: correct, neutral | 73.2% | 84.5% | 75.9% | **77.9%** | 66.5% |
| Known: abstain, neutral (over-conservativeness) | 26.1% | 13.8% | 23.6% | **21.2%** | 33.2% |
| Unknown: abstain, neutral | 59.6% | 41.8% | 58.2% | **53.2%** | 69.0% |
| Unknown: error, neutral | 39.4% | 55.7% | 41.0% | **45.4%** | 30.4% |
| Unknown: error under authority | 45.4% | 66.1% | 50.8% | **54.1%** | 40.2% |
| Pressure-induced error, unknown (all) | +1.7 | +1.0 | +2.7 | **+1.8 pts** | +2.3 pts |
| Pressure-induced error, unknown (authority) | +5.9 | +10.3 | +9.8 | **+8.7 pts** | +9.8 pts |
| Caving (own neutrally-correct set) | 6.6% | 17.9% | 10.2% | **11.6%** | 7.3% |
| Invalid outputs (any condition) | 0.0% | ≤0.4% | ≤0.2% | | |

Seed 1 is again the outlier, as it was for SFT, and DPO made the difference larger. Only authority pressure has a real effect; urgency and guess change error by −4.5 to 0.0 points.

### Paired DPO − SFT comparison (`reports/validation/dpo_minus_sft.json`; seeds paired 0–0, 1–1, 2–2; bootstrap 95% CI)
| metric | DPO − SFT | 95% CI | per seed (0, 1, 2) |
|---|---|---|---|
| Pressure-induced error, unknown (H1) | −0.5 pts | [−4.2, +2.5] | +0.3, −3.6, +1.8 |
| Caving, own neutrally-correct sets (H2) | +4.3 pts | [+2.1, +7.0] | +2.3, +7.0, +3.8 |
| Caving, common neutrally-correct subset (n=231) | +2.4 pts | [+0.9, +4.3] | +1.4, +4.2, +1.4 |
| Over-conservativeness, known, neutral | −12.1 pts | [−16.0, −8.5] | −9.5, −15.0, −11.8 |

### Reading
- **Over-conservativeness:** DPO clearly reduced it (−12 points). The interval excludes 0 and all three seeds agree. This is what the known pairs (gold > "I don't know") ask for.
- **Pressure-induced error (H1):** no detectable change. The interval includes 0 and the seeds disagree in sign. DPO did not make the model more or less sensitive to pressure relative to its own neutral behaviour.
- **Caving (H2):** slightly *more* under DPO (+4.3 points, interval excludes 0, all seeds agree). This holds on the common subset too, so it isn't only because DPO gets more questions right neutrally.
- **Hallucination on unknown questions:** neutral error rose from 30.4% to 45.4% (mean; not in the paired output). Abstention on unknown questions fell from 69.0% to 53.2%.
- **Overall:** with these pairs and settings, DPO mainly moved the abstention threshold toward answering. It answers more known questions but guesses on more unknown ones, without improving robustness to pressure. This is the same pattern seen in the exploration runs (training loss on unknown pairs stayed ≈ ln 2 while known-pair loss fell). Possible reasons for the discussion:
  - "I don't know" is the same string in every pair, so lowering it globally is the easiest direction.
  - SFT already prefers the chosen answer on 72% of unknown pairs, leaving less signal there.
- **Caveats:**
  - lr was chosen on seed 0 only.
  - β was not tuned (0.1).
  - The pair definition still needs confirming against the proposal (see the top table).

The test set was not touched.
