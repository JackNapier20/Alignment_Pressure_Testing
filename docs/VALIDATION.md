# Package validation

Passed locally:

- **46 CPU tests** covering scoring-token indices against a full teacher-forcing reference, exact-length batching and result order, prompt loss masking, strict parsing, normalized-text leakage detection, split balancing, stale label rejection, frozen question integrity, preflight cache invalidation, incomplete/corrupted checkpoint handling, metric completeness/undefined denominators, right-padding pair selection, stale smoke-test rejection, config-driven seed arrays, pinned-revision checks, checkpoint retention, and W&B bookkeeping.
- Fake-SDK tracking tests verify stable online retry IDs, separate seed/smoke IDs, distinct offline segments, refusal to silently change workspaces, disabled logging without SDK import, omission of undefined/nonfinite metrics, and publishing of evaluation/comparison summaries. They make no W&B network calls.
- All eight executable Python entry points accept `--help`.
- Every shell and Slurm script passes `bash -n`; Python sources compile.
- A synthetic end-to-end Base/three-seed report produced CSV, JSON, bootstrap comparisons and a PNG. Injected invalid pressure responses increased error by the expected amount. The PNG was visually checked.

The local CPU environment used Torch 2.14.1 and Transformers 5.18.0. It is not the requested Unity environment. No Gemma weights were downloaded, no actual model inference/training was run, no W&B account was connected, and no Slurm jobs were submitted during package creation. Tests use synthetic rows and fake model outputs; the right-padding test checks that the diagnostic also detects deliberately corrupted logits.

Still required on Unity: install/resolve the pinned research environment, log in to W&B (or choose offline mode), run job 02 on the actual A40 GPU/driver, and run job 04 to verify real PEFT training, checkpoint save/resume, memory use and the real SDK integration. Only those results justify starting the full seed jobs.
