# MP3 SQL Repair Agent: Final English Export

The submitted entry point is `submission/submission.py`, with the frozen configuration `submission/config.json`. It combines pinned Qwen3-0.6B, the existing correction LoRA, bounded structural candidates, actual tool feedback, and a lightweight pairwise selector. No weights or query policies were changed while preparing this export.

## Measured results and scope

| Evaluation | Correct / total | Accuracy | Scope |
| --- | --- | --- | --- |
| GPU development validation | 99 / 120 | 82.50% | Complete validation; all three instances required |
| Windows CPU validation | 97 / 120 | 80.83% | Complete validation; all three instances required |
| Windows CPU test | 181 / 240 | 75.42% | Complete official test; all three instances required |
| Ubuntu CPU portability check | 2 / 3 | Partial check only | First three validation tasks; all three instances scored |

The original complete test outputs are `outputs/test.json` and `outputs/test-score.json`. They are unchanged official outputs, not reconstructed scores. Their prediction fingerprint matches. Test errors were not used to fit parameters or change the frozen agent.

Test prediction took 4,806.91 seconds, supervised scoring 42.44 seconds, and peak process working set was 5,012,656,128 bytes (4.67 GiB). The model loaded once and made 321 completions. Charged tools total 1,175, with a per-question maximum of eight.

The Linux check was run in a separate Ubuntu 22.04.5 LTS VirtualBox VM with four virtual CPUs and 6 GiB configured RAM. It completed live model generation, tool interaction, and scoring for the fixed first three validation tasks. Two were correct and one incorrect, exactly matching the corresponding Windows predictions and complete tool traces. Prediction took 56.38 seconds, scoring 0.23 seconds, and peak RSS was 4,860,649,472 bytes (4.53 GiB). This is not a complete Linux validation or test benchmark and does not establish full-test Linux accuracy or resource use.

## Export layout

```text
report.pdf                 Final English report
report/report.tex          Editable English LaTeX source and build instructions
submission/                Actual entry point, modules, frozen config, small assets
outputs/                   Complete unchanged official test prediction and score
training/                  Training configs, logs, checkpoint proofs and provenance
evidence/validation_cpu/    Complete original CPU validation records
evidence/validation_gpu/    GPU validation predictions, scores and resource records
evidence/ablations/         Controlled ablation configurations and official scores
evidence/test_windows_cpu/  Test resource logs, runtime freeze and full model log
evidence/linux_smoke/       Three-task Linux predictions, score, environment and logs
experiments/v2_runtime/     Frozen runtime for historical controlled ablations
checks/                    Export checks, transcript replay and Linux check helper
prepare_base.py            Explicit provisioning and hash verification of the base
reproduce.py               Offline CPU prediction/scoring with resource supervision
worker.py                  Bootstrap for unchanged official predictor and scorer
file_manifest.json         File sizes and SHA-256 fingerprints
```

The separate adapter ZIP contains exactly `adapter_config.json` and `adapter_model.safetensors` at its root. Base weights, official databases, virtual environments, caches, private keys and optimizer pickle files are excluded. Paths in historical logs describe their original execution environment; they are evidence, not portable launch paths.

## Fixed model identity

- Repository: `Qwen/Qwen3-0.6B`
- Immutable revision: `c1899de289a04d12100db370d81485cdf75e47ca`
- Actual language-model parameter count including LoRA: 597,196,800
- Trainable adapter parameters: 1,146,880; 112 A/B tensors
- Target modules: `q_proj` and `v_proj` in all 28 attention layers
- LoRA: rank 8, alpha 16, dropout 0.05
- Adapter weight SHA-256: `753627ebfd93cf615f2825716d175bdbf43e6f618ad8eaaf6dcb963580ca54f9`

The loader uses the bundled `submission/base_model_manifest.json` when a clean base snapshot lacks custom download metadata. This deployment fallback changes no algorithm, configuration or weights. All nine declared base assets are verified by hash.

## Environment

Use Python 3.12; both checked environments used 3.12.14. Principal packages are Torch 2.7.1, Transformers 4.53.2, PEFT 0.17.1, Accelerate 1.10.1, tokenizers 0.21.4, NumPy 2.5.4, psutil 7.0.0 and SQLGlot 27.29.0. The Windows environment used Torch 2.7.1+cu118 in CPU mode; the Linux check used Torch 2.7.1+cpu. Complete measured environments are in `tested_environment.json` and `evidence/linux_smoke/dependencies.txt`.

Example Linux installation:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-runtime.txt
```

No GPU, external model API, or remote model code is required. Provisioning may use the network; scored inference uses local files and offline loading.

## Provision the fixed base separately

Unpack the adapter ZIP into a separate directory. Keep the original official project, data and evaluator unchanged in another directory; this source export does not replace the official package.

```bash
python prepare_base.py --model-dir /models/qwen3 --download
# If files already exist, verify without downloading:
python prepare_base.py --model-dir /models/qwen3
```

Downloads happen only with the explicit `--download` option. Do not merge the adapter into the base or upload base weights.

## Reproduce the complete official test

```bash
python reproduce.py --official-root /path/to/official-package \
  --base-model /models/qwen3 --adapter-dir /models/adapter \
  --split test --enable-test --output /runs/final-test
```

The output directory must not already exist. The wrapper fixes CPU FP32, four computation threads, CPU affinity, one prediction worker, no quantization, and offline model loading. It invokes the unchanged official `mp3_sql.predict` and `mp3_sql.score` modules. Prediction is limited to 7,200 seconds, scoring to 180 seconds, and resident memory to 16 GiB. It saves stage states, logs, prompts, generations, resource measurements and fatal errors. It kills its own process tree if a budget is exceeded. Test ablations are prohibited by the wrapper.

Use `--split validation` without `--enable-test` for complete validation. Historical GPU results are not substituted for CPU results, and identical seeds do not guarantee identical output across hardware or operating systems.

Windows PowerShell uses the same wrapper with local paths, for example:

```powershell
python .\reproduce.py --official-root "C:\MP3_OFFICIAL" --base-model "C:\models\qwen3" --adapter-dir "C:\models\adapter" --split test --enable-test --output "C:\runs\final-test"
```

## Reproduce only the small Linux check

```bash
python checks/linux_smoke.py --official-root /path/to/official-package \
  --base-model /models/qwen3 --adapter-dir /models/adapter \
  --output /runs/linux-smoke
```

This helper fixes the first three validation tasks, verifies the frozen runtime and adapter, and uses the unchanged official `rollout` and `score_document` functions. It selects the corresponding three records from the original references for scoring; expected outputs and database hashes are unchanged. Its documents explicitly contain `full_benchmark=false`. Do not upload this partial score as the complete test score. The original Windows and Linux sample both score 2/3, with zero gains and zero losses.

## Controlled ablations

On complete validation only, add `--ablation weak_evidence`, `--ablation pair_selector`, `--ablation semantic_candidates`, or `--ablation adaptive_second`. These use `experiments/v2_runtime/` and their frozen configurations, keeping the LoRA and generation settings unchanged. The historical GPU chain is 89 -> 97 -> 98 -> 99 correct out of 120; paired gains/losses are recorded in the report. It is not a CPU ablation measurement or a standalone estimate of LoRA's benefit.

## Training provenance and assistance

The final adapter continues from initialization checkpoint step 480, selected from a five-epoch development study. Continuation makes 637 updates over 480 original views plus 157 real correction views, with a reset optimizer. Targets are official training reference SQL, verified during material construction on three instances. Cached hints are not treated as reference targets. Repeated views are not new independent questions. `training/data_provenance.json` indexes per-example sources, target hashes and recorded verification; full official data is not copied into the export.

The enabled pairwise selector is a lightweight linear model fitted only to training data (739 pairs from 69 questions, database-grouped internal development split, L2 coefficient 0.001). Two generic rankers are disabled. Historical scripts are audit material and are not called during inference. No training was launched for this final export.

Codex assisted with design, coding, debugging, research and report preparation. Final inference calls only the local model and official tools. Validation and test answers are not added to training.

## Inspecting logs and report source

The complete test model log is stored losslessly as `evidence/test_windows_cpu/model_log.jsonl.gz`. Decompress it using Python's standard `gzip` module. No prompts or generations were removed. The prediction and score JSON files remain uncompressed and unchanged under `outputs/`.

The original three-task smoke and 120-task recorded replay under `checks/` are explicitly labeled; neither is represented as a fresh complete benchmark. The final English PDF is `report.pdf`, with editable source and compilation instructions under `report/`.
