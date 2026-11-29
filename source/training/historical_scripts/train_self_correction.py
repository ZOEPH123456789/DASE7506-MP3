"""Continue the selected adapter on paired control/correction data, one pass only."""
import argparse
from datetime import datetime
import hashlib,json,os,random,shutil,time,traceback
from pathlib import Path
from lora_three_step_probe import ROOT,REPO,REVISION,write,fingerprint

def digest(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',type=Path,required=True);parser.add_argument('--adapter',type=Path,required=True);parser.add_argument('--probe',action='store_true')
    args=parser.parse_args();data_dir=args.data_dir.resolve()
    manifest=json.loads((data_dir/'dataset_manifest.json').read_text(encoding='utf-8'))
    assert digest(data_dir/manifest['dataset_file'])==manifest['sha256']
    data=json.loads((data_dir/manifest['dataset_file']).read_text(encoding='utf-8'))
    assert data['split']=='train' and 480<data['n']<=960 and data['scanned']==480
    assert not data['validation_accessed'] and not data['test_accessed']
    assert data['controller_sha256']==digest(ROOT/'submission_feedback_retry/submission.py')
    source=ROOT/'outputs/allcall_train_inputs_20261114_001251/training_material_3072/training_dataset.json'
    assert data['source_original_sha256']==digest(source)
    gold={s['task_id']:s['target_sql'] for s in json.loads(source.read_text(encoding='utf-8'))['samples']}
    assert digest(Path(data['capture_directory'])/'model_log.jsonl')==data['capture_log_sha256']
    assert digest(data_dir.parent/'target_recheck.json')==data['target_recheck_sha256']
    target_recheck=json.loads((data_dir.parent/'target_recheck.json').read_text(encoding='utf-8'))
    samples=data['samples'];assert len(samples)==data['n']
    assert all(s['task_id'] in gold and s['target_sql']==gold[s['task_id']] for s in samples)
    assert len({s['sample_id'] for s in samples})==len(samples)
    assert sum(s['kind']=='original' for s in samples)==480
    planned=6 if args.probe else len(samples)
    sequence_cap=data['token_limit'];assert sequence_cap in (3072,4096)
    adapter_path=args.adapter.resolve();adapter_config=json.loads((adapter_path/'adapter_config.json').read_text(encoding='utf-8'))
    assert adapter_config['r']==8 and adapter_config['lora_alpha']==16 and set(adapter_config['target_modules'])=={'q_proj','v_proj'}
    assert adapter_config['base_model_name_or_path']==REPO and adapter_config['revision']==REVISION
    assert adapter_config['lora_dropout']==.05 and adapter_config['bias']=='none' and adapter_config['modules_to_save'] is None
    for sample in samples:
        evidence=data_dir/sample['evidence_file']
        assert digest(evidence)==sample['evidence_sha256']
        e=json.loads(evidence.read_text(encoding='utf-8'))
        assert sample['three_instance_verified'] and sample['prompt_captured_without_target_access']
        assert sample['target_sql']==e['reference_source']['gold_sql']==e['target_prediction']['sql']
        grade=e['three_instance_score'];assert grade['n']==1 and grade['correct']==1
        assert len(grade['per_question'][0]['cases'])==3 and all(c['passed'] for c in grade['per_question'][0]['cases'])
        if sample['kind']!='original':
            assert sample['fresh_target_verification_sha256']==data['target_recheck_sha256']
            fresh=target_recheck[sample['task_id']];assert fresh['passed'] and len(fresh['cases'])==3 and all(c['passed'] for c in fresh['cases'])
    out=ROOT/'outputs'/('self_correction_'+('probe' if args.probe else data['variant'])+'_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False);print(str(out),flush=True)
    write(out/'training_started.json',dict(pid=os.getpid(),started=datetime.now().astimezone().isoformat(),planned_steps=planned))
    started=time.perf_counter();completed=[]
    def log(event,**fields):
        record=dict(time=datetime.now().astimezone().isoformat(),event=event,**fields)
        with (out/'training_log.jsonl').open('a',encoding='utf-8') as h:h.write(json.dumps(record,ensure_ascii=False)+'\n')
        print(json.dumps(record,ensure_ascii=False),flush=True)
    try:
        log('imports_start',training_tasks=480,training_examples=len(samples),planned_steps=planned)
        import torch,psutil
        from transformers import AutoTokenizer,AutoModelForCausalLM
        from peft import PeftModel
        from safetensors import safe_open
        torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(20261113)
        base=ROOT/'models'/('Qwen3-0.6B-'+REVISION)
        provenance=json.loads((base/'download_provenance.json').read_text(encoding='utf-8'))
        assert provenance['repo']==REPO and provenance['revision']==REVISION
        for asset in provenance['files']:assert digest(base/asset['file'])==asset['sha256']
        tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
        encoded=[]
        for sample in samples:
            text=tokenizer.apply_chat_template(sample['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            prefix=tokenizer(text,add_special_tokens=False)['input_ids']
            target=tokenizer(sample['target_sql'],add_special_tokens=False)['input_ids']+[tokenizer.eos_token_id]
            assert len(prefix)+len(target)<=sequence_cap and len(prefix)==sample['prompt_tokens'] and len(target)==sample['target_tokens']
            encoded.append(dict(ids=prefix+target,labels=[-100]*len(prefix)+target))
        log('load_start',min_tokens=min(len(e['ids']) for e in encoded),max_tokens=max(len(e['ids']) for e in encoded))
        model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,
                use_safetensors=True,torch_dtype=torch.float16,attn_implementation='sdpa').to('cuda')
        model.config.use_cache=False
        model=PeftModel.from_pretrained(model,adapter_path,is_trainable=True,autocast_adapter_dtype=True)
        model.peft_config['default'].base_model_name_or_path=REPO;model.peft_config['default'].revision=REVISION
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads()
        trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        assert all(('.lora_A.' in n or '.lora_B.' in n) and not any(s in n for s in ('embed_tokens','lm_head','modules_to_save','bias')) for n,p in trainable)
        assert all(p.dtype==torch.float32 for n,p in trainable)
        assert sum(p.numel() for p in model.parameters())<=1_000_000_000
        order=[];rng=random.Random(20261113)
        if args.probe:
            longest=max(range(len(samples)),key=lambda i:len(encoded[i]['ids']))
            choices=[longest]
            for target_length in (1900,1000):choices.append(min((i for i in range(len(samples)) if i not in choices),key=lambda i:abs(len(encoded[i]['ids'])-target_length)))
            order=choices*2
        else:
            order=list(range(len(samples)));rng.shuffle(order)
        assert len(order)==planned
        plan=dict(evaluation_controller='submission_feedback_retry',evaluation_controller_sha256=digest(ROOT/'submission_feedback_retry/submission.py'),repo=REPO,revision=REVISION,training_tasks=480,training_examples=len(samples),planned_steps=planned,passes=1 if not args.probe else None,probe=args.probe,variant=data['variant'],
                  dataset=str(data_dir/'training_dataset.json'),dataset_sha256=manifest['sha256'],
                  sample_schedule=[samples[i]['sample_id'] for i in order],seed=20261113,
                  initialized_from=str(adapter_path),initial_adapter_sha256=digest(adapter_path/'adapter_model.safetensors'),optimizer_initialized_fresh=True,
                  trainable_parameters=sum(p.numel() for n,p in trainable),
                  actual_parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameter_names=[n for n,p in trainable],
                  rank=8,alpha=16,dropout=.05,target_modules=['q_proj','v_proj'],bias='none',modules_to_save=None,
                  learning_rate=.0001,batch_size=1,gradient_accumulation_steps=1,
                  base_dtype='float16',adapter_dtype='float32',loss_on='Target tokens only',
                  max_sequence_tokens=sequence_cap,truncation=False,validation_accessed=False,test_accessed=False,
                  source_sha256=digest(Path(__file__)))
        write(out/'training_config.json',plan)
        before=fingerprint(model,False);adapter_before=fingerprint(model,True)
        write(out/'initialization_proof.json',dict(frozen_base_fingerprint=before,initial_adapter_fingerprint=adapter_before,adapter_source_sha256=plan['initial_adapter_sha256']))
        params=[p for n,p in trainable];opt=torch.optim.AdamW(params,lr=.0001,weight_decay=0)
        scaler=torch.amp.GradScaler('cuda',init_scale=128)
        model.train();torch.cuda.reset_peak_memory_stats();log('model_ready',trainable_parameters=plan['trainable_parameters'])
        for step,index in enumerate(order,1):
            sample=samples[index];e=encoded[index];tick=time.perf_counter()
            log('step_start',step=step,total_steps=planned,task_id=sample['task_id'])
            inputs=torch.tensor([e['ids']],device='cuda');labels=torch.tensor([e['labels']],device='cuda')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                loss=model(input_ids=inputs,attention_mask=torch.ones_like(inputs),labels=labels,use_cache=False).loss
            assert torch.isfinite(loss).item(),'Non-finite loss'
            scaler.scale(loss).backward();scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(params,1.0);assert torch.isfinite(norm).item(),'Non-finite gradients'
            scale=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=scale,'Skipped optimizer update'
            torch.cuda.synchronize();info=psutil.Process().memory_info()
            result=dict(step=step,total_steps=planned,task_id=sample['task_id'],loss=float(loss.detach()),
                        seconds=time.perf_counter()-tick,total_tokens=len(e['ids']),
                        gradient_norm=float(norm),gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),rss_bytes=info.rss,
                        peak_working_set_bytes=getattr(info,'peak_wset',None))
            completed.append(result);log('step_complete',**result)
            write(out/'run_state.json',dict(stage='training',completed_steps=step,planned_steps=planned))
            del loss,inputs,labels
            if step%100==0 or step==planned:
                checkpoint=out/('checkpoint_'+str(step));checkpoint.mkdir()
                proof=fingerprint(model,False);assert before==proof,'Frozen base changed'
                stage=checkpoint/'staging';model.save_pretrained(stage,safe_serialization=True,save_embedding_layers=False)
                target=checkpoint/'adapter';target.mkdir()
                for name in ('adapter_config.json','adapter_model.safetensors'):shutil.copy2(stage/name,target/name)
                with safe_open(target/'adapter_model.safetensors',framework='pt',device='cpu') as h:
                    assert all(k.endswith('.lora_A.weight') or k.endswith('.lora_B.weight') for k in h.keys())
                    assert sum(h.get_tensor(k).numel() for k in h.keys())==plan['trainable_parameters']
                write(checkpoint/'proof.json',dict(step=step,frozen_base_unchanged=True,frozen_base_fingerprint=proof,
                    files=[dict(file=p.name,sha256=digest(p)) for p in target.iterdir()]))
                torch.save(dict(completed_steps=step,optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                    torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),schedule=order,
                    dataset_sha256=manifest['sha256']),checkpoint/'local_optimizer_state.pt')
                log('checkpoint_saved',step=step,adapter_directory=str(target),frozen_base_unchanged=True)
        after=fingerprint(model,False);assert before==after,'Frozen base changed'
        assert adapter_before!=fingerprint(model,True),'Adapter did not change'
        staging=out/'checkpoint_staging';model.save_pretrained(staging,safe_serialization=True,save_embedding_layers=False)
        export=out/'adapter';export.mkdir()
        for filename in ('adapter_config.json','adapter_model.safetensors'):shutil.copy2(staging/filename,export/filename)
        with safe_open(export/'adapter_model.safetensors',framework='pt',device='cpu') as h:
            keys=list(h.keys());assert all(k.endswith('.lora_A.weight') or k.endswith('.lora_B.weight') for k in keys)
            assert sum(h.get_tensor(k).numel() for k in keys)==plan['trainable_parameters']
        result=dict(completed_steps=len(completed),planned_steps=planned,training_tasks=480,training_examples=len(samples),steps=completed,
                    seconds=time.perf_counter()-started,adapter_directory=str(export),frozen_base_unchanged=True,
                    frozen_base_fingerprint_before=before,frozen_base_fingerprint_after=after,
                    gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    adapter_tensor_count=len(keys),adapter_files=[dict(file=p.name,bytes=p.stat().st_size,sha256=digest(p)) for p in export.iterdir()],
                    validation_accessed=False,test_accessed=False)
        write(out/'pilot_training_result.json',result);write(out/'run_state.json',dict(stage='training_complete',completed_steps=planned,planned_steps=planned))
        log('training_complete',completed_steps=planned,adapter_directory=str(export),seconds=result['seconds'],
            frozen_base_unchanged=True,gpu_peak_allocated_bytes=result['gpu_peak_allocated_bytes'])
    except BaseException as error:
        failure=dict(stage='failed',completed_steps=len(completed),planned_steps=planned,error=str(error),traceback=traceback.format_exc())
        write(out/'failure.json',failure);write(out/'run_state.json',failure)
        log('training_failed',completed_steps=len(completed),error=str(error));raise

if __name__=='__main__':main()
