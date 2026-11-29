"""Run the first three validation episodes on real tools; never a full benchmark.

Uses unchanged official rollout and score_document functions. The scorer receives
the explicitly selected IDs from the original reference file, with expected
answers and database hashes unchanged. No training or test split is opened.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--official-root', type=Path, required=True)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--adapter-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    runtime = source / 'submission'
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(PYTHONUTF8='1', MP3_MODEL_ROLE='current',
        MP3_BASE_MODEL=str(args.base_model.resolve()),
        MP3_ADAPTER_DIR=str(args.adapter_dir.resolve()), MP3_DEVICE='cpu',
        MP3_DTYPE='float32', MP3_QUANTIZATION='none',
        MP3_MODEL_LOG=str(out/'model_log.jsonl'), CUDA_VISIBLE_DEVICES='',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
        OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4')
    import psutil
    proc = psutil.Process()
    allowed = proc.cpu_affinity()
    chosen = allowed[::2][:4]
    if len(chosen) < 4:
        chosen = allowed[:4]
    proc.cpu_affinity(chosen)
    sys.path[:0] = [str(runtime), str(args.official_root.resolve())]
    started = time.perf_counter()
    sha = lambda p: hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
    state = dict(status='running', stage='preflight', completed=0, total=3,
                 mode='portability_smoke', split='validation', full_benchmark=False)
    write(out/'run_state.json', state)
    try:
        frozen = json.loads((source/'evidence/test_windows_cpu/frozen_runtime.json').read_text())
        for name, expected in frozen['files'].items():
            assert sha(runtime/name) == expected, 'Frozen runtime changed: '+name
        adapter_sha = sha(args.adapter_dir/'adapter_model.safetensors')
        assert adapter_sha == '753627ebfd93cf615f2825716d175bdbf43e6f618ad8eaaf6dcb963580ca54f9'
        from mp3_sql.common import load_bank, digest, PROTOCOL, BUDGET
        from mp3_sql.environment import Tools, rollout
        import submission
        rows, manifest, folder = load_bank('validation')
        rows = rows[:3]
        write(out/'run_config.json', dict(mode='portability_smoke', split='validation',
            selected_ids=[r['id'] for r in rows], threads=4, cpu_affinity=chosen,
            platform=platform.platform(), python=sys.version, base_model=str(args.base_model),
            adapter_sha256=adapter_sha, runtime_frozen=True, full_benchmark=False,
            test_evaluated=False, network_used_during_inference=False))
        tools = Tools(folder, manifest)
        predictions = []
        state['stage'] = 'predict'
        write(out/'run_state.json', state)
        for row in rows:
            predictions.append(rollout(row, tools, submission.create_agent(runtime/'config.json')))
            state['completed'] = len(predictions)
            write(out/'run_state.json', state)
            print(json.dumps(dict(completed=len(predictions), total=3, task_id=row['id'])), flush=True)
        prediction_seconds = time.perf_counter()-started
        document = dict(protocol=PROTOCOL, split='validation', budget=BUDGET,
            bank_sha256=digest(folder/'validation.jsonl'),
            manifest_sha256=digest(folder/'manifest.json'), predictions=predictions,
            prediction_seconds=prediction_seconds, subset_task_ids=[r['id'] for r in rows],
            mode='portability_smoke', full_benchmark=False)
        write(out/'predictions.json', document)
        state['stage'] = 'score'
        write(out/'run_state.json', state)
        # References are imported only after the agent has finished all episodes.
        from mp3_sql.score import load_cases, score_document
        import mp3_sql.score as official_scorer
        cases, case_root = load_cases('validation', folder)
        selected = dict(cases, ids=[r['id'] for r in rows],
                        tasks={r['id']:cases['tasks'][r['id']] for r in rows})
        score_started = time.perf_counter()
        score = score_document(document, rows, manifest, folder, selected, case_root, workers=4)
        score.update(mode='portability_smoke', full_benchmark=False, split='validation',
            scorer_sha256=sha(Path(official_scorer.__file__)),
            original_references_sha256=sha(folder/'validation_references.json'),
            predictions_sha256=sha(out/'predictions.json'),
            scoring_seconds=time.perf_counter()-score_started)
        write(out/'score.json', score)
        events=[json.loads(line) for line in (out/'model_log.jsonl').read_text().splitlines()]
        loads=[e for e in events if e.get('event')=='load']
        assert len(loads)==1 and loads[0]['device']=='cpu'
        import resource
        from importlib.metadata import version
        summary=dict(passed=True, mode='portability_smoke', full_benchmark=False,
            split='validation', n=3, correct=score['correct'], instances_per_task=3,
            prediction_seconds=prediction_seconds, scoring_seconds=score['scoring_seconds'],
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            cpu_seconds=sum(proc.cpu_times()[:2]), threads=4, cpu_affinity=chosen,
            platform=platform.platform(), python=sys.version,
            versions={n:version(n) for n in ['torch','transformers','peft','numpy','psutil','sqlglot']},
            model_loads=1, model_calls=sum(e.get('event')=='completion' for e in events),
            adapter_sha256=adapter_sha, runtime_frozen=True, official_scorer_unmodified=True,
            network_used_during_inference=False, test_evaluated=False,
            completed_at=datetime.datetime.now().astimezone().isoformat())
        write(out/'summary.json', summary)
        state.update(status='complete', stage='complete', correct=score['correct'])
        write(out/'run_state.json', state)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    except BaseException as error:
        state.update(status='failed', error=str(error), traceback=traceback.format_exc())
        write(out/'run_state.json', state)
        raise


if __name__=='__main__':
    main()
