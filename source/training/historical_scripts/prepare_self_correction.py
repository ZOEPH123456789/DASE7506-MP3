"""Build paired train-only materials from actual second-call failure prompts.

Only official verified train references supply targets. No validation labels.
"""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import argparse,copy,hashlib,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mp3_sql.common import load_bank,digest,result_fingerprint,write_json
from mp3_sql.score import load_cases
from mp3_sql.sqlite_tool import execute_sql
from submission_feedback_retry.cpu_controller import key
ORIGINAL=ROOT/'outputs/allcall_train_inputs_20261114_001251/training_material_3072'
REVISION='c1899de289a04d12100db370d81485cdf75e47ca'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def data_sha(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--capture',type=Path,required=True);args=parser.parse_args()
    capture=args.capture.resolve();assert read(capture/'run_state.json')['status']=='complete'
    out=ROOT/'outputs'/('self_correction_material_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
    print(str(out),flush=True)
    rows,manifest,folder=load_bank('train');row_by_id={r['id']:r for r in rows}
    official,cases_root=load_cases('train',folder)
    original=read(ORIGINAL/'training_dataset.json');assert original['n']==480
    assert digest(ORIGINAL/'training_dataset.json')==read(ORIGINAL/'dataset_manifest.json')['sha256']
    samples={s['task_id']:s for s in original['samples']};assert set(samples)==set(row_by_id)
    document=read(capture/'predictions.json');assert document['split']=='train' and len(document['predictions'])==480
    assert document['bank_sha256']==digest(folder/'train.jsonl')
    logs=defaultdict(list)
    for line in (capture/'model_log.jsonl').read_text(encoding='utf-8').splitlines():
        e=json.loads(line)
        if e.get('task_id'):logs[e['task_id']].append(e)
    candidates=[];excluded=[]
    for task_id,sample in samples.items():
        calls=[e for e in logs[task_id] if e['event']=='completion'];assert calls
        assert calls[0]['messages']==sample['messages'],task_id
        if len(calls)<2:excluded.append(dict(id=task_id,reason='no_second_call'));continue
        second=calls[1];assert second['attempt']==2
        payload=json.loads(second['messages'][-1]['content']);previous=payload['previous_model_proposals']
        feedback=payload['latest_tool_feedback']
        if not previous or not previous[-1]['parsed'] or not previous[-1]['already_checked']:
            excluded.append(dict(id=task_id,reason='previous_proposal_not_checked'));continue
        proposal=next((e for e in logs[task_id] if e['event']=='proposal' and e['attempt']==1),None)
        if not proposal or not proposal['parsed'] or key(proposal['candidate'])!=key(feedback['sql']) or feedback['observation'].get('matches_example') is not False:
            excluded.append(dict(id=task_id,reason='no_explicit_failure_of_first_model_sql'));continue
        error=feedback['observation'].get('error') or {};message=error.get('message','').lower()
        if any(t in message for t in ['unable to open','database is locked','memory','timeout','timed out','interrupted']):
            excluded.append(dict(id=task_id,reason='environment_or_resource_failure',error=error));continue
        if key(proposal['candidate'])==key(sample['target_sql']):
            excluded.append(dict(id=task_id,reason='failed_sql_equals_verified_target'));continue
        evidence=ORIGINAL/sample['evidence_file'];assert digest(evidence)==sample['evidence_sha256']
        proof=read(evidence);assert proof['reference_source']['gold_sql']==sample['target_sql']
        candidates.append(dict(task_id=task_id,messages=second['messages'],wrong_sql=proposal['candidate'],
            actual_feedback=feedback,attempt=2,target_sql=sample['target_sql'],capture_completion=second))
    def verify(candidate):
        row=row_by_id[candidate['task_id']];tables=[t['name'] for t in manifest['databases'][row['db_id']]['schema']]
        results=[]
        for case in official['tasks'][row['id']]:
            path=cases_root/case['path'];assert digest(path)==case['database_sha256']
            r=execute_sql(path,candidate['target_sql'],tables,False)
            results.append(dict(passed=bool(r['ok'] and result_fingerprint(r,row['ordered'])==case['expected']),error=r['error'],database_sha256=case['database_sha256']))
        return candidate['task_id'],dict(passed=all(r['passed'] for r in results),cases=results)
    with ThreadPoolExecutor(max_workers=4) as pool:verified=dict(pool.map(verify,candidates))
    accepted=[]
    for c in candidates:
        if verified[c['task_id']]['passed']:accepted.append(c)
        else:excluded.append(dict(id=c['task_id'],reason='fresh_target_verification_failed',proof=verified[c['task_id']]))
    assert accepted,'No reliable corrective examples'
    write_json(out/'target_recheck.json',verified);write_json(out/'excluded.json',excluded)
    write_json(out/'self_error_pairs.json',accepted)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models'/('Qwen3-0.6B-'+REVISION),local_files_only=True,trust_remote_code=False)
    variants={};maximum=0
    for variant in ('control','correction'):
        destination=out/variant;destination.mkdir()
        for sample in original['samples']:
            source=ORIGINAL/sample['evidence_file'];assert digest(source)==sample['evidence_sha256']
            shutil.copy2(source,destination/sample['evidence_file'])
        material=[]
        for sample in original['samples']:
            s=copy.deepcopy(sample);s.update(sample_id='original/'+s['task_id'],kind='original');material.append(s)
        for c in accepted:
            s=copy.deepcopy(samples[c['task_id']]);s.update(sample_id='extra/'+s['task_id'],kind='control_repetition' if variant=='control' else 'self_correction')
            if variant=='correction':s['messages']=c['messages']
            s['fresh_target_verification_sha256']=digest(out/'target_recheck.json')
            material.append(s)
        for s in material:
            rendered=tokenizer.apply_chat_template(s['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            s['prompt_tokens']=len(tokenizer(rendered,add_special_tokens=False)['input_ids'])
            s['target_tokens']=len(tokenizer(s['target_sql'],add_special_tokens=False)['input_ids'])+1
            maximum=max(maximum,s['prompt_tokens']+s['target_tokens'])
        variants[variant]=dict(split='train',samples=material,n=len(material),scanned=480,variant=variant,
            controller_sha256=digest(ROOT/'submission_feedback_retry/submission.py'),
            source_original_sha256=digest(ORIGINAL/'training_dataset.json'),capture_directory=str(capture),
            capture_log_sha256=digest(capture/'model_log.jsonl'),target_recheck_sha256=digest(out/'target_recheck.json'),
            validation_accessed=False,test_accessed=False)
    assert maximum<=4096,('Actual sequence exceeds planned resource-probe range',maximum)
    cap=3072 if maximum<=3072 else 4096
    for variant,data in variants.items():
        data['token_limit']=cap;destination=out/variant
        write_json(destination/'training_dataset.json',data)
        write_json(destination/'dataset_manifest.json',dict(dataset_file='training_dataset.json',sha256=digest(destination/'training_dataset.json'),n=data['n'],max_sequence_tokens=cap))
    assert [(s['sample_id'],s['task_id'],s['target_sql']) for s in variants['control']['samples']]==[(s['sample_id'],s['task_id'],s['target_sql']) for s in variants['correction']['samples']]
    summary=dict(original_tasks=480,corrective_examples=len(accepted),steps_per_arm=480+len(accepted),
        variants=['control','correction'],max_actual_sequence=maximum,sequence_cap=cap,
        exclusion_counts=dict(Counter(e['reason'] for e in excluded)),first_inputs_identical=480,
        targets_freshly_verified=len(accepted),instances_per_target=3,validation_accessed=False,test_accessed=False,
        example=accepted[0],note='Same480 original samples in both arms; extra slots pair the same questions and targets, differing only in first-call versus actual second-call failure context.')
    write_json(out/'material_summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='example'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
