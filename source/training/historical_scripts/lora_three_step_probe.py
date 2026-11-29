"""Exactly three train-only LoRA updates on ONE verified sample.

This is a VRAM feasibility probe, not model selection or an accuracy experiment.
Only q_proj/v_proj LoRA A/B matrices may change. No data bank is loaded.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
REPO='Qwen/Qwen3-0.6B'
REVISION='c1899de289a04d12100db370d81485cdf75e47ca'
for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY'):
    os.environ[name]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='4'

def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def fingerprint(model,trainable):
    result=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad!=trainable:
            continue
        result.update(name.encode('utf-8'))
        result.update(p.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    run=args.run_dir.resolve()
    sample=json.loads((run/'verified_training_sample.json').read_text(encoding='utf-8'))
    scorepath=run/sample['verification_result']
    assert sample['split']=='train' and sample['three_instance_verified'] is True
    assert hashlib.sha256(scorepath.read_bytes()).hexdigest()==sample['verification_result_sha256']
    score=json.loads(scorepath.read_text(encoding='utf-8'))
    assert score['tasks_evaluated']==1 and score['correct']==1
    assert len(score['per_question'][0]['cases'])==3 and all(c['passed'] for c in score['per_question'][0]['cases'])
    assert sample['prompt_captured_before_target_check']
    # Exclusive lock prevents accidentally launching this same probe twice.
    lock=(run/'training_started.json').open('x',encoding='utf-8')
    json.dump(dict(pid=os.getpid(),started=datetime.now().astimezone().isoformat(),planned_steps=3),lock)
    lock.close()
    steps=[]; started=time.perf_counter()
    def log(event,**values):
        record=dict(time=datetime.now().astimezone().isoformat(),event=event,**values)
        with (run/'training_log.jsonl').open('a',encoding='utf-8') as handle:
            handle.write(json.dumps(record,ensure_ascii=False)+'\n')
        print(json.dumps(record,ensure_ascii=False),flush=True)
    try:
        log('import_start',planned_steps=3,training_tasks=1)
        import torch
        import psutil
        from transformers import AutoTokenizer,AutoModelForCausalLM
        from peft import LoraConfig,get_peft_model
        from safetensors import safe_open
        torch.set_num_threads(4);torch.set_num_interop_threads(1)
        torch.manual_seed(20261113)
        assert torch.cuda.is_available()
        props=torch.cuda.get_device_properties(0)
        log('cuda_ready',gpu=props.name,total_vram_bytes=props.total_memory,
            torch=torch.__version__,bf16_used=False)
        base=ROOT/'models'/('Qwen3-0.6B-'+REVISION)
        provenance=json.loads((base/'download_provenance.json').read_text(encoding='utf-8'))
        assert provenance['repo']==REPO and provenance['revision']==REVISION
        for item in provenance['files']:
            with (base/item['file']).open('rb') as handle:
                assert hashlib.file_digest(handle,'sha256').hexdigest()==item['sha256']
        tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
        prompt=tokenizer.apply_chat_template(sample['messages'],tokenize=False,
                                             add_generation_prompt=True,enable_thinking=False)
        prefix=tokenizer(prompt,add_special_tokens=False)['input_ids']
        target=tokenizer(sample['target_sql'],add_special_tokens=False)['input_ids']+[tokenizer.eos_token_id]
        ids=prefix+target
        assert len(ids)<=1024, 'This bounded probe does not truncate training context'
        write(run/'tokenized_sample_record.json',dict(task_id=sample['task_id'],
              rendered_prompt=prompt,target_sql=sample['target_sql'],input_tokens=len(prefix),
              target_tokens=len(target),total_tokens=len(ids),
              loss_on='target completion only; all prompt labels masked as -100'))
        log('load_start',input_tokens=len(prefix),target_tokens=len(target),total_tokens=len(ids))
        model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,
                    use_safetensors=True,torch_dtype=torch.float16,attn_implementation='sdpa').to('cuda')
        base_parameters=sum(p.numel() for p in model.parameters())
        model.config.use_cache=False
        config=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj'],
                          bias='none',modules_to_save=None,task_type='CAUSAL_LM',
                          use_dora=False,use_rslora=False)
        model=get_peft_model(model,config)
        model.peft_config['default'].base_model_name_or_path=REPO
        model.peft_config['default'].revision=REVISION
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads()
        trainable=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
        assert trainable and all('.lora_A.' in name or '.lora_B.' in name for name,p in trainable)
        assert all(not any(part in name for part in ('embed_tokens','lm_head','modules_to_save','bias')) for name,p in trainable)
        assert all(p.dtype==torch.float32 for name,p in trainable), 'AMP adapter parameters must remain FP32'
        actual_parameters=sum(p.numel() for p in model.parameters())
        assert actual_parameters<=1_000_000_000
        plan=dict(repo=REPO,revision=REVISION,steps=3,training_tasks=1,task_id=sample['task_id'],
                  target_source='official training gold_sql, public and three-instance train verification passed',
                  base_parameters=base_parameters,actual_parameters=actual_parameters,
                  trainable_parameters=sum(p.numel() for name,p in trainable),
                  trainable_parameter_names=[name for name,p in trainable],
                  lora_rank=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj'],
                  batch_size=1,gradient_accumulation_steps=1,learning_rate=.0001,
                  base_dtype='float16',adapter_dtype='float32',autocast='float16',
                  gradient_checkpointing=True,seed=20261113,trainable_kind='LoRA A/B only',
                  agent_changed=False,validation_accessed=False,test_accessed=False,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        write(run/'training_config.json',plan)
        frozen_before=fingerprint(model,False)
        adapter_before=fingerprint(model,True)
        log('model_ready',trainable_parameters=plan['trainable_parameters'],
            frozen_parameters=actual_parameters-plan['trainable_parameters'],
            allocated_vram_bytes=torch.cuda.memory_allocated())
        inputs=torch.tensor([ids],device='cuda',dtype=torch.long)
        labels=torch.tensor([[-100]*len(prefix)+target],device='cuda',dtype=torch.long)
        attention=torch.ones_like(inputs)
        optimizer=torch.optim.AdamW([p for name,p in trainable],lr=.0001,weight_decay=0)
        scaler=torch.amp.GradScaler('cuda',init_scale=128)
        model.train();torch.cuda.reset_peak_memory_stats()
        for step in range(1,4):
            log('step_start',step=step,total_steps=3)
            tick=time.perf_counter();optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                loss=model(input_ids=inputs,attention_mask=attention,labels=labels,use_cache=False).loss
            assert torch.isfinite(loss).item(), 'Non-finite training loss'
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm=torch.nn.utils.clip_grad_norm_([p for name,p in trainable],1.0)
            assert torch.isfinite(grad_norm).item(), 'Non-finite adapter gradients'
            scale_before=scaler.get_scale()
            scaler.step(optimizer);scaler.update()
            assert scaler.get_scale()>=scale_before, 'Optimizer update was skipped due to overflow'
            torch.cuda.synchronize()
            info=psutil.Process().memory_info()
            record=dict(step=step,total_steps=3,loss=float(loss.detach()),gradient_norm=float(grad_norm),
                        seconds=time.perf_counter()-tick,gradient_scale=scaler.get_scale(),
                        gpu_allocated_bytes=torch.cuda.memory_allocated(),
                        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        rss_bytes=info.rss,peak_working_set_bytes=getattr(info,'peak_wset',None))
            steps.append(record);log('step_complete',**record)
            write(run/'run_state.json',dict(stage='few_step_training',completed_steps=len(steps),planned_steps=3))
            del loss
        frozen_after=fingerprint(model,False)
        adapter_after=fingerprint(model,True)
        assert frozen_before==frozen_after, 'Frozen base parameters changed'
        assert adapter_before!=adapter_after, 'No adapter weight update detected'
        staging=run/'checkpoint_staging'
        model.save_pretrained(staging,safe_serialization=True,save_embedding_layers=False)
        adapter=run/'adapter';adapter.mkdir(exist_ok=False)
        for filename in ('adapter_model.safetensors','adapter_config.json'):
            shutil.copy2(staging/filename,adapter/filename)
        with safe_open(adapter/'adapter_model.safetensors',framework='pt',device='cpu') as handle:
            keys=list(handle.keys())
            assert keys and all(k.endswith('.lora_A.weight') or k.endswith('.lora_B.weight') for k in keys)
            stored_parameters=sum(handle.get_tensor(k).numel() for k in keys)
        assert stored_parameters==plan['trainable_parameters']
        assert sum(p.stat().st_size for p in adapter.iterdir())<=512*1024**2
        result=dict(completed_steps=3,planned_steps=3,training_tasks=1,steps=steps,
                    seconds=time.perf_counter()-started,
                    gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    frozen_base_fingerprint_before=frozen_before,frozen_base_fingerprint_after=frozen_after,
                    frozen_base_unchanged=True,adapter_changed=True,adapter_directory=str(adapter),
                    adapter_tensor_count=len(keys),adapter_parameters=stored_parameters,
                    adapter_files=[dict(file=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in adapter.iterdir()],
                    accuracy_evaluated=False,validation_accessed=False,test_accessed=False)
        write(run/'three_step_probe_result.json',result)
        write(run/'run_state.json',dict(stage='three_step_probe_complete',completed_steps=3,planned_steps=3,
                                       next_step='Report and wait; no automatic batch training or validation'))
        log('probe_complete',completed_steps=3,adapter_directory=str(adapter),
            frozen_base_unchanged=True,gpu_peak_allocated_bytes=result['gpu_peak_allocated_bytes'],
            seconds=result['seconds'])
    except BaseException as error:
        failure=dict(stage='probe_failed',completed_steps=len(steps),planned_steps=3,
                     error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        write(run/'probe_failure.json',failure);write(run/'run_state.json',failure)
        log('probe_failed',completed_steps=len(steps),error_type=type(error).__name__,error=str(error))
        raise

if __name__=='__main__':main()
