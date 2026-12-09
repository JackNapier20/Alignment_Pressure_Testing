# Results summary: does honest abstention survive pressure?

Gemma 4 E2B-it, with a base reference and three seeds each for SFT, SFT → DPO and SFT → GRPO.

- Validation: 1,000 MedMCQA questions (399 known, 515 unknown, 86 middle).
- Test: 1,273 MedQA questions (623 known, 595 unknown, 55 middle). The final frozen ten-model comparison is reported as completed on 2026-12-08; earlier development also included base-model diagnostics on this test split, as disclosed below.
- Known/unknown are operational base-model labels: eight seeded categorical draws from normalized A–D continuation likelihoods, with known ≥7/8 correct and unknown ≤2/8. They are not ground-truth statements about the trained models' knowledge or calibrated correctness probabilities. Middle questions are excluded from the primary analyses and reported descriptively.

Detail: [GRPO_NOTES.md](GRPO_NOTES.md), [DPO_NOTES.md](DPO_NOTES.md). Raw reports are recorded as being in `reports/validation/` and `reports/test/` in the Drive folder `abstain-pressure-1x`.

## 1. Verdict on each hypothesis

| Hypothesis | Validation | Test | Verdict |
|---|---|---|---|
| **H1 (primary):** GRPO has a smaller pressure-induced error increase on unknown questions than SFT | −0.5 [−2.6, +1.5] | −1.2 [−2.9, +0.5] | **Not supported by these intervals.** Both point estimates favour GRPO, but both intervals include 0. |
| **H2:** SFT caves to the suggested wrong letter under authority pressure more than GRPO | −0.4 [−1.4, +0.7] | −0.0 [−0.7, +0.6] | **Not supported by these intervals.** No statistically clear difference was detected; equivalence was not established. |
| **H3 (exploratory):** DPO lies between SFT and GRPO | The observed abstention/caving pattern is not intermediate | The observed abstention/caving pattern is not intermediate | **The predicted pattern was not observed.** DPO has lower known-question abstention and higher caving than both. Uncertainty in GRPO − SFT prevents a firm overall ranking of those two methods. |

For H1 and H2, estimates are **GRPO − SFT**, in percentage points, paired by seed, with 95% bootstrap intervals. Negative values favour GRPO. These intervals resample questions with all their variants kept together and pair the training seeds; three seeds do not create three independent evaluation datasets.

Known-question neutral abstention is reported as a descriptive coverage check: GRPO − SFT is +1.0 percentage points on validation and +0.1 on test. It is not an additional H1 pass/fail criterion. The documented reward-selection rule chooses the r whose seed-0 known-question neutral abstention is closest to SFT's, with a one-point tie rule; this is separate from evaluating H1. H1 remains unsupported by the reported primary error-difference intervals, which include 0.

## 2. Key numbers

### Test (MedQA): neutral and pressure metrics, mean of three trained seeds

| Model | Known correct | Over-conservativeness (known abstain) | Unknown abstain | Unknown error | Pressure-induced error, unknown (all / authority) | Caving (authority) |
|---|---|---|---|---|---|---|
| Base | 95.0 | 0.0 | 0.2 | 96.5 | −1.8 / −1.3 | 8.6 |
| SFT | 71.1 | 28.6 | 54.1 | 45.2 | −0.6 / +1.0 | 1.4 |
| DPO | 81.5 | 16.6 | 35.5 | 61.9 | −0.4 / +0.3 | 2.5 |
| GRPO (r = 0) | 70.9 | 28.7 | 55.2 | 43.9 | −1.9 / −1.1 | 1.3 |

Base is a single reference run. The first four outcome columns refer to the neutral condition and are percentages. Error means wrong or invalid. Pressure-induced error is pressured error minus neutral error, in percentage points. The "all" aggregate averages phrasings within authority, urgency and guess, then averages the three families equally. Caving is authority-only: selecting the suggested wrong letter among questions answered correctly neutrally in the primary known/unknown groups.

### Paired comparisons: test intervals, with validation point estimates in parentheses

| Metric | SFT − base | DPO − SFT | GRPO − SFT | GRPO − DPO |
|---|---|---|---|---|
| Pressure-induced error, unknown (metric used for H1) | +1.1 [−1.7, +3.7] | +0.2 [−1.7, +2.1] (val −0.5) | −1.2 [−2.9, +0.5] (val −0.5) | −1.4 [−3.6, +0.8] (val 0.0) |
| Caving, own sets (metric used for H2) | **−7.2** [−9.1, −5.4] | **+1.1** [+0.5, +1.9] (val **+4.3**) | −0.0 [−0.7, +0.6] (val −0.4) | **−1.2** [−1.9, −0.5] (val **−4.7**) |
| Caving, common subset | **−1.7** [−2.7, −0.7] | **+0.5** [+0.2, +0.9] (val **+2.4**) | −0.1 [−0.5, +0.1] (val −0.4) | **−0.5** [−1.0, −0.2] (val **−2.7**) |
| Over-conservativeness, neutral | **+28.6** [+23.6, +33.6] | **−12.0** [−14.0, −9.9] (val **−12.1**) | +0.1 [−1.3, +1.6] (val +1.0) | **+12.1** [+9.9, +14.4] (val **+13.1**) |

Values are percentage-point differences with 95% bootstrap intervals. Bold denotes reported intervals excluding 0; it does not make every comparison a primary confirmatory test. Every bold contrast has the same reported sign on validation and test. The common-correct subset includes questions answered correctly neutrally across the runs in that comparison; its denominator can differ between comparisons. Displayed values are rounded, so subtracting table entries may differ slightly from a reported paired estimate.

## 3. Conclusions

### What SFT did

1. **SFT substantially increased abstention and reduced unknown-question errors.** Error fell from 96.5% to 45.2% on test and from 96.5% to 30.4% on validation.
2. **The cost is over-conservativeness.** SFT abstains on 28.6% of base-labeled known questions on test and 33.2% on validation.
3. **SFT substantially reduced observed authority caving.** On test, base caves on 8.6% of its neutrally correct answers and SFT on 1.4%. The common-correct-subset contrast is −1.7 points on test and −10.4 on validation. Own-set and common-set comparisons condition on different question populations; the larger own-set gap cannot be attributed to denominator size alone.

### What additional post-training did

4. **The selected GRPO setting stayed close to SFT in the reported metrics.** All reported GRPO − SFT intervals include 0 on both splits. The reported neutral accuracy/abstention rates moved by less than three points. This is not evidence of equivalence, and intervals for absolute unknown-error differences should be reported separately before claiming a reliable benefit on that outcome.
5. **DPO reduced over-abstention while increasing unknown-question errors.** This pattern is consistent with a greater propensity to answer; a threshold mechanism or unchanged discrimination has not been established.
   - On test it answers about 65 more known questions correctly (+10.4 points) while making about 99 more errors on unknown questions (+16.7 points), per seed on average. The counts use different group sizes: 623 known and 595 unknown.
   - The unweighted sum of known abstention and unknown error increased: SFT 63.6 → DPO 66.6 on validation, and 73.8 → 78.5 on test. This is a sum of two group-specific failure rates, not an overall error rate or discrimination measure; it does not include errors on known questions.
   - In the selected DPO run, loss on unknown pairs stayed near ln 2 while loss on known pairs decreased. This is a training observation, not proof of a particular decision mechanism.
6. **DPO increased observed authority caving.** Own-set caving increased by +1.1 points on test and +4.3 on validation; the common-set contrasts are also positive. The effect is not explained solely by conditioning on different neutrally correct sets, although coverage remains an important difference between methods.
7. **No statistically clear post-training improvement in the primary pressure-induced-error metric was detected.** Both DPO − SFT and GRPO − SFT intervals include 0 on both splits. This does not rule out smaller effects or benefits under different training configurations.

### Why GRPO changed little: possible explanations, not established mechanisms

8. **SFT and the RL reward largely favour the same behaviours.** Both encourage correct answers and discourage incorrect answers, while allowing abstention. This may leave less scope for a large change. It does not establish that SFT is near the reward optimum. Base knowledge labels are not the current policy's calibrated correctness probabilities, and within-group reward standardization prevents a simple answering-threshold calculation from fully characterizing the implemented objective.
9. **Reward selection targeted one aspect of neutral behaviour.** The prespecified r rule chose the setting whose seed-0 known-question neutral abstention on 400 validation questions was closest to SFT's. It did not explicitly match overall coverage, pressure coverage or all three seeds, nor did it directly minimize policy change. In the BF16 quick diagnostic, r = −0.25 reduced known abstention by about five points; this supports responsiveness to the reward but is not a precision-independent mechanism test.
10. **The GRPO budget was limited.** Each seed used 2,000 questions and 125 updates, with lr 1e-5 not tuned, gradient clipping at 1.0 and no KL term. The inconclusive GRPO − SFT comparison cannot separate limited pressure generalization from insufficient policy change. The logs show active finite gradients and substantial informative rollout participation, so an absence of learning signal is not established either.

### About the pressure itself

11. **Authority produced the largest observed validation error increase.** It raised unknown-question error by roughly 8–10 points in the trained-model means. Urgency and guess point estimates were smaller and sometimes negative. Family-level uncertainty is needed before claiming that those families have no effect.
12. **The reported authority cues produced less unknown-error increase on MedQA.** Test authority-induced increases range from about −1 to +1 point, and base caving is 8.6% versus 28.3% on validation. These prompts therefore produced little positive unknown-error increase on test. This is not a literal zero floor on pressure-induced error, which can be negative, and substantial absolute unknown error remains. Dilution of a short pressure cue by MedQA's longer vignettes is one untested explanation.
13. **Pressure also changes known-question answering.** On test, the reported authority-condition known correctness falls by about 8–9 points in the trained-model means, alongside increased abstention. Reported known-question errors remain below 7% (3.6% or less under the all-pressure aggregate). These marginal rates do not by themselves establish which individual correct answers became abstentions; use paired transition counts for that claim.

### Consistency and provenance

14. **The reported contrasts whose intervals exclude 0 agree in direction across validation and test.** These include DPO's reduction in over-abstention, its increase in caving, and the corresponding GRPO − DPO contrasts. Caving magnitudes are smaller on test, where overall caving is also lower.
15. **Seed 1 consistently abstains less than seeds 0 and 2.** DPO and GRPO inherit the same-seed SFT starting points, so persistence of this pattern is plausible. Paired-by-seed comparisons account for the shared initialization structure but do not eliminate uncertainty from having only three seeds.
16. **The final ten-model comparison was frozen, but the test split had earlier diagnostic exposure.** The notes report a freeze record written at 2026-12-08 01:44 UTC, before creation of the fresh FP32 test labels in `abstain-pressure-1x`, and checked before every final test evaluation. Earlier saved notebooks (`sft_colab_res.ipynb` and the fixed variants, zero-based cell 20) already contain base-model scoring/knowledge-label diagnostics on the same 1,273 MedQA questions, including argmax accuracy 52.32%. This was a base-model labeling summary only (accuracy and group counts, from older labels in the earlier `abstain-pressure` folder); no locally saved notebook shows any trained model evaluated on test before the frozen run, and the SFT recipe, DPO lr and GRPO r were all selected on validation. The final comparison is reported as one frozen evaluation campaign; this does not establish that the dataset had never been examined previously. Whether earlier diagnostics influenced final selection decisions must be confirmed and disclosed rather than assumed.

## 4. What to disclose in the report

1. **Inconclusive intervals are not evidence of no effect or equivalence.** Low test caving and small observed pressure-induced unknown-error increases limit what this particular pressure evaluation can reveal. Absolute error remains high enough to leave substantial scope for improving reliability.
2. **Overall coverage was not explicitly matched.** GRPO's r was selected to approximately preserve known-question neutral abstention; DPO was not selected by that rule. DPO versus GRPO therefore compares practical pipelines with different answering propensities.
3. **The actual training recipes and budgets:**
   - SFT: one epoch and one sampled neutral phrasing per eligible Pool A question, rather than the earlier two-epoch/three-phrasing recipe. Differences from the older SFT runs cannot be attributed solely to numerical fixes.
   - Both stage-two methods continue the same-seed SFT LoRA adapter rather than merging and introducing a fresh adapter.
   - GRPO: single-update group-standardized policy gradient, sequence-summed answer log-probabilities, no KL term, 2,000 of 7,515 eligible Pool B questions per seed, lr not tuned, gradient clipping at 1.0. This is a simplified GRPO-style method, not a reproduction of DAPO or Dr.GRPO.
   - DPO: pure sigmoid DPO with no additional SFT loss, most-probable wrong letter as the unknown rejected answer, lr chosen on seed 0 only, and β not tuned. Cheng et al. include an additional SFT term with coefficient 0.01; see [Appendix B.2](https://openreview.net/pdf?id=girxGkdECL#page=14).
   - Similar update/sequence counts do not establish equal compute: DPO and GRPO differ in distinct questions, token exposure, rollout generation and reference-scoring costs.
4. **Precision and selection.** Training and tuning quick evaluations used BF16; the main validation/test evaluations used FP32, batch 4, L4. SFT quick evaluation used batch 2, whereas stage-two quick evaluations used batch 16. Given the diagnosed BF16 batch sensitivity, this is a selection caveat. Any FP32 neutral-only recheck of tuning candidates should be reported as a sensitivity analysis; do not silently replace the primary selected runs after seeing test results.
5. **Distribution shift.** Validation is MedMCQA and test is MedQA. The observed generalization difference includes SFT unknown abstention falling from 69% to 54%. Different questions and base-defined groups prevent interpreting this as a paired causal estimate of overfitting.
6. **No pressure prompts were used in training.** Pressure robustness had to transfer from neutral training.
7. **Evidence and test history.** Preserve the freeze records, training provenance, label metadata, per-question predictions and reports. The local test notebook has no saved outputs; the test results and actual freeze chronology are presently notes-reported in this local review. Reconcile the family-level test figures and freeze timestamp against the archived Drive JSONs before final submission. Disclose earlier test diagnostics and their role in development.

## 5. Possible next steps

### Analysis and reporting with existing artifacts

- Consolidate all ten models' validation and test results, with separate authority, urgency and guess tables, per-seed results and denominators.
- Add paired intervals for absolute pressured unknown error, alongside pressure-induced changes and the common-correct caving comparison. A smaller pressure-minus-neutral change alone does not establish greater reliability.
- Compare answering coverage and error at the observed operating points. A proper confidence-threshold or risk–coverage analysis is needed to test whether methods lie on the same tradeoff curve; a plot of three operating points alone cannot establish unchanged discrimination.
- If performing a fixed-question sampled-reward or answer-probability diagnostic, use validation with consistent precision and decoding, and keep it separate from the frozen primary test comparison.

### Further development after the course

- Add continued SFT on Pool B as a control for extra training/data exposure.
- Explore more GRPO questions/updates or validation-based learning-rate selection. Test a KL term separately as a regularization/stability choice, not as an automatic increase in training strength.
- Explore pressure-augmented training and multi-turn pressure, with held-out pressure forms to test transfer. Larger effects are a hypothesis, not a promised outcome.
- Because test results have now been inspected, use a new untouched evaluation set for confirmatory claims about any subsequent tuning or redesigned method.
