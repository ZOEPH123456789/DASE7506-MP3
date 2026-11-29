# DASE7506 MP3: SQL Repair Agent

Final artifacts dated 30 November 2026. Code, configuration and model weights were frozen before the complete official test evaluation.

## Submission artifacts

- [Source export ZIP](MP3_source_20261130.zip): code, frozen configuration, dependency lists, English report and LaTeX source, training records, raw validation and test outputs, logs and reproduction instructions.
- [LoRA adapter ZIP](MP3_adapter_20261130.zip): exactly `adapter_config.json` and `adapter_model.safetensors`.
- [English report](report.pdf).
- [Complete unchanged official test score](test-score.json).
- [SHA-256 checksums](SHA256SUMS).

For immutable URLs, use this folder at its full commit SHA rather than the moving branch name. The source ZIP excludes base weights, the official dataset, databases, virtual environments, caches and private keys.

## Complete official test result

**181 correct out of 240 (75.41666666666667%)**, with all three database instances required per task. This is the complete Windows CPU test result from the unchanged official scorer, not a validation score or public-example pass rate. Prediction took 4,806.91 seconds, supervised scoring 42.44 seconds, and peak process working set was approximately 4.67 GiB, using four computation threads and one prediction worker.

Complete validation: Windows CPU 97/120 (80.83%); GPU development 99/120 (82.50%). A separate Ubuntu 22.04.5 VM completed a fixed three-validation-task portability check: 2/3 correct, with identical predictions and tool traces to the corresponding Windows records. This is not a full Linux benchmark. No full test rerun or new training was performed for publication.

## Model and method

The agent combines local model proposals, bounded SQL structural rules, an actual-feedback ledger, and a lightweight pairwise candidate selector.

- Base: `Qwen/Qwen3-0.6B`
- Pinned revision: `c1899de289a04d12100db370d81485cdf75e47ca`
- Actual language-model parameters including adapter: 597,196,800
- LoRA parameters: 1,146,880; rank 8, alpha 16, dropout 0.05, `q_proj`/`v_proj` only
- Inference: local CPU FP32, no quantization, offline loading
- Budget: at most two completions of 384 new tokens, and eight charged tool calls per task
- Adapter SHA-256: `753627ebfd93cf615f2825716d175bdbf43e6f618ad8eaaf6dcb963580ca54f9`

Training targets come only from official training references; correction views use real training-task errors and tool feedback. Validation and test answers are not added to training. Codex assisted development and report preparation; scored inference calls only the local model and official tools.

## Reproduction

Unpack the source export and adapter ZIP separately. Install the listed dependencies, preserve the original official project and evaluator, and provision the pinned base model. From the unpacked source export:

```bash
python prepare_base.py --model-dir /models/qwen3 --download
python reproduce.py --official-root /path/to/official-package \
  --base-model /models/qwen3 --adapter-dir /models/adapter \
  --split test --enable-test --output /runs/final-test
```

Detailed instructions, controlled ablations and the small Linux check command are in the source README and English report.

Course submission portal: https://xudongwu-0.github.io/courses/dase7506/mp3/

Publishing these artifacts does not itself create a score-submission issue on the course site. The student must select the complete score JSON, enter their student ID and immutable source/adapter URLs, and finish the course site's GitHub issue workflow.
