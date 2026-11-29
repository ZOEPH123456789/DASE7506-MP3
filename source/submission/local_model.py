"""One pinned, local-only Qwen model, cached per prediction process."""
import hashlib
import json
import os
from pathlib import Path
import time

REPO = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
_runtime = None

def append_log(record):
    destination = os.environ.get('MP3_MODEL_LOG')
    if not destination:
        raise RuntimeError('MP3_MODEL_LOG is required for model audit records')
    with Path(destination).open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')

def memory():
    import psutil
    info = psutil.Process().memory_info()
    return dict(rss_bytes=info.rss, peak_working_set_bytes=getattr(info, 'peak_wset', None))

class LocalModel:
    def __init__(self):
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        global REPO,REVISION
        role=os.environ.get('MP3_MODEL_ROLE','current')
        registry={'current':('Qwen/Qwen3-0.6B','c1899de289a04d12100db370d81485cdf75e47ca'),'distil':('distil-labs/distil-qwen3-0.6b-text2sql','7d03d0de546c51a2f4d01a6d870df84ed2eff8fd'),'csc':('cycloneboy/CscSQL-Merge-Qwen2.5-Coder-0.5B-Instruct','d17cd2e24fb28922cc7209267f97a7226434ecfe')}
        REPO,REVISION=registry[role]
        if role!='current' and os.environ.get('MP3_ADAPTER_DIR'):raise ValueError('Never attach the old adapter to another public model')
        started = time.perf_counter()
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        self.device = os.environ.get('MP3_DEVICE', 'cpu')
        if self.device not in ('cpu', 'cuda'):
            raise ValueError('MP3_DEVICE must be cpu or cuda')
        path = Path(os.environ['MP3_BASE_MODEL']).resolve()
        manifest_path = path / 'download_provenance.json'
        if not manifest_path.exists():
            manifest_path = Path(__file__).resolve().parent / 'base_model_manifest.json'
        provenance = json.loads(manifest_path.read_text(encoding='utf-8'))
        if provenance['repo'] != REPO or provenance['revision'] != REVISION:
            raise ValueError('Unexpected base model identity')
        for item in provenance['files']:
            actual = hashlib.file_digest((path / item['file']).open('rb'), 'sha256').hexdigest()
            if actual != item['sha256']:
                raise ValueError('Model asset checksum mismatch: ' + item['file'])
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        precision = os.environ.get('MP3_DTYPE', 'float16' if self.device=='cuda' else 'float32')
        if precision not in ('float16','float32') or (self.device=='cpu' and precision!='float32'):
            raise ValueError('Unsupported precision; CPU requires float32')
        dtype = getattr(torch, precision)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            torch_dtype=dtype, attn_implementation='sdpa').to(self.device).eval()
        parameters = sum(p.numel() for p in self.model.parameters())
        if parameters > 1_000_000_000:
            raise ValueError('Model parameter budget exceeded')
        base_parameter_bytes = sum(p.numel()*p.element_size() for p in self.model.parameters())
        quantization = os.environ.get('MP3_QUANTIZATION', 'none')
        if quantization not in ('none','dynamic_int8') or (quantization!='none' and self.device!='cpu'):
            raise ValueError('Dynamic int8 is CPU-only')
        if quantization=='dynamic_int8':
            from torch.ao.quantization import quantize_dynamic, default_dynamic_qconfig
            # Preserve the tied embedding/lm_head matrix unchanged.
            spec = {name: default_dynamic_qconfig for name,module in self.model.named_modules()
                    if isinstance(module,torch.nn.Linear) and name!='lm_head'}
            torch.backends.quantized.engine = 'fbgemm'
            quantize_dynamic(self.model, spec, dtype=torch.qint8, inplace=True)
            packed = [module for module in self.model.modules()
                      if isinstance(module,torch.ao.nn.quantized.dynamic.Linear)]
            deployed_parameters = sum(p.numel() for p in self.model.parameters()) + sum(m.weight().numel() for m in packed)
            if deployed_parameters != parameters:
                raise ValueError('Quantization changed declared parameter count')
        adapter_identity = None
        adapter_location = os.environ.get('MP3_ADAPTER_DIR')
        if adapter_location:
            if quantization != 'none':
                raise ValueError('Pilot comparison requires unchanged nonquantized base')
            adapter_path = Path(adapter_location).resolve()
            if {p.name for p in adapter_path.iterdir()} != {'adapter_config.json','adapter_model.safetensors'}:
                raise ValueError('Adapter directory must contain exactly the two approved files')
            adapter_config = json.loads((adapter_path/'adapter_config.json').read_text(encoding='utf-8'))
            if (adapter_config['peft_type']!='LORA' or adapter_config['bias']!='none'
                    or adapter_config.get('modules_to_save') or adapter_config.get('use_dora')
                    or adapter_config.get('base_model_name_or_path')!=REPO
                    or adapter_config.get('revision')!=REVISION
                    or set(adapter_config['target_modules'])!={'q_proj','v_proj'}):
                raise ValueError('Adapter identity or trainable module declaration is invalid')
            from safetensors import safe_open
            with safe_open(adapter_path/'adapter_model.safetensors',framework='pt',device='cpu') as handle:
                keys = list(handle.keys())
                if not keys or not all(k.endswith('.lora_A.weight') or k.endswith('.lora_B.weight') for k in keys):
                    raise ValueError('Only LoRA A/B tensors are allowed')
                adapter_parameters = sum(handle.get_tensor(k).numel() for k in keys)
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path, is_trainable=False,
                                                   local_files_only=True).eval()
            if any(p.requires_grad for p in self.model.parameters()):
                raise ValueError('All inference parameters must be frozen')
            parameters = sum(p.numel() for p in self.model.parameters())
            if parameters > 1_000_000_000:
                raise ValueError('Base plus adapter exceeds actual parameter limit')
            adapter_identity = dict(directory=str(adapter_path),parameters=adapter_parameters,
                    config_sha256=hashlib.sha256((adapter_path/'adapter_config.json').read_bytes()).hexdigest(),
                    weights_sha256=hashlib.sha256((adapter_path/'adapter_model.safetensors').read_bytes()).hexdigest())
        self.identity = dict(repo=REPO, revision=REVISION, adapter=adapter_identity,
                             parameters=parameters, dtype=str(dtype), device=self.device, attention='sdpa',
                             quantization=quantization,
                             weight_sha256=next(x['sha256'] for x in provenance['files'] if x['file']=='model.safetensors'))
        append_log(dict(event='load', **self.identity, seconds=time.perf_counter()-started,
                        base_parameter_bytes=base_parameter_bytes,
                        torch=torch.__version__, **memory()))

    def generate(self, messages, task_id, purpose, attempt, max_new_tokens):
        import torch
        assert 1 <= max_new_tokens <= 2048
        text = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(text, return_tensors='pt').to(self.device)
        if inputs.input_ids.shape[1] > 12000:
            raise ValueError('Prompt exceeds declared 12000 token context cap')
        if self.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        sampled = attempt > 1
        if sampled:
            torch.manual_seed(17 + attempt)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=sampled,
                                         temperature=.7 if sampled else None,
                                         top_p=.8 if sampled else None, top_k=20 if sampled else None,
                                         pad_token_id=self.tokenizer.eos_token_id)
        if self.device == 'cuda':
            torch.cuda.synchronize()
        duration = time.perf_counter() - started
        tokens = output[0, inputs.input_ids.shape[1]:]
        completion = self.tokenizer.decode(tokens, skip_special_tokens=True)
        append_log(dict(event='completion', task_id=task_id, purpose=purpose, attempt=attempt,
                        messages=messages, rendered_prompt=text, completion=completion,
                        input_tokens=inputs.input_ids.shape[1], output_tokens=len(tokens),
                        max_new_tokens=max_new_tokens, hit_token_limit=len(tokens)>=max_new_tokens,
                        decoding='sampled' if sampled else 'greedy', seed=17+attempt if sampled else None,
                        seconds=duration, tokens_per_second=len(tokens)/duration, **self.identity,
                        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if self.device=='cuda' else None,
                        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved() if self.device=='cuda' else None,
                        **memory()))
        return '' if len(tokens)>=max_new_tokens else completion

def generate(*args, **kwargs):
    global _runtime
    if _runtime is None:
        _runtime = LocalModel()
    return _runtime.generate(*args, **kwargs)
