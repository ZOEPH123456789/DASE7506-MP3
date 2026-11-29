"""Offline CPU validation/test reproduction. No fitting or model downloads."""
import argparse,json,os,sys,time,subprocess,hashlib,traceback
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent
def write(p,v):
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--official-root',type=Path,required=True);ap.add_argument('--base-model',type=Path,required=True);ap.add_argument('--adapter-dir',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--split',choices=['validation','test'],default='validation');ap.add_argument('--enable-test',action='store_true');ap.add_argument('--ablation',choices=['weak_evidence','pair_selector','semantic_candidates','adaptive_second']);a=ap.parse_args()
 if a.split=='test' and not a.enable_test:ap.error('Review package leaves test untouched. Add --enable-test only after explicit authorization and freezing.')
 if a.split=='test' and a.ablation:ap.error('Do not tune ablations on test')
 official=a.official_root.resolve();assert (official/'mp3_sql/predict.py').is_file();runtime=ROOT/'experiments/v2_runtime' if a.ablation else ROOT/'submission';config=ROOT/'experiments/configs'/(a.ablation+'.json') if a.ablation else runtime/'config.json';out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
 env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONPATH=str(runtime)+os.pathsep+str(official),MP3_MODEL_ROLE='current',MP3_BASE_MODEL=str(a.base_model.resolve()),MP3_ADAPTER_DIR=str(a.adapter_dir.resolve()),MP3_DEVICE='cpu',MP3_DTYPE='float32',MP3_QUANTIZATION='none',MP3_MODEL_LOG=str(out/'model_log.jsonl'),CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4')
 write(out/'run_config.json',dict(split=a.split,configuration=json.loads(config.read_text()),threads=4,device='cpu',base_repo='Qwen/Qwen3-0.6B',revision='c1899de289a04d12100db370d81485cdf75e47ca',runtime=str(runtime),base_model=str(a.base_model.resolve()),adapter=str(a.adapter_dir.resolve()),test_authorized=a.enable_test,ablation=a.ablation))
 try:
  for stage,limit in [('predict',7200),('score',180)]:
   write(out/'run_state.json',dict(status='running',stage=stage));started=time.perf_counter();peak=tree_peak=0;cpu={}
   with (out/(stage+'.stdout.txt')).open('wb') as so,(out/(stage+'.stderr.txt')).open('wb') as se:
    p=subprocess.Popen([sys.executable,'-X','utf8',str(ROOT/'worker.py'),'--official-root',str(official),'--runtime',str(runtime),'--config',str(config),'--split',a.split,'--stage',stage,'--output',str(out)],cwd=official,env=env,stdout=so,stderr=se);write(out/'active_process.json',dict(pid=p.pid,stage=stage));proc=psutil.Process(p.pid)
    while p.poll() is None:
     try:members=[proc,*proc.children(recursive=True)]
     except psutil.Error:members=[]
     total=0
     for m in members:
      try:mi=m.memory_info();peak=max(peak,mi.rss,getattr(mi,'peak_wset',0));total+=mi.rss;ct=m.cpu_times();cpu[m.pid]=max(cpu.get(m.pid,0),ct.user+ct.system)
      except psutil.Error:pass
     tree_peak=max(tree_peak,total)
     if time.perf_counter()-started>limit or max(peak,tree_peak)>16*1024**3:
      for m in reversed(members):
       try:m.kill()
       except psutil.Error:pass
      p.wait();raise RuntimeError('Time or resident-memory budget exceeded')
     time.sleep(.5)
   write(out/(stage+'.resources.json'),dict(returncode=p.returncode,seconds=time.perf_counter()-started,peak_process_working_set_bytes=peak,sampled_peak_tree_rss_bytes=tree_peak,sampled_cpu_seconds=sum(cpu.values()),device='cpu'));assert p.returncode==0,(out/(stage+'.stderr.txt')).read_text(encoding='utf-8')[-4000:]
  score=json.loads((out/(a.split+'-score.json')).read_text());write(out/'run_state.json',dict(status='complete',split=a.split,correct=score['correct'],n=score['n']));print(json.dumps(dict(correct=score['correct'],n=score['n'],predictions=str(out/(a.split+'.json')),score=str(out/(a.split+'-score.json')))))
 except BaseException as error:write(out/'run_state.json',dict(status='failed',error=str(error),traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
