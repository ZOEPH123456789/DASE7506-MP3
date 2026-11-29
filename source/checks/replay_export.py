"""Exact validation transcript parity; this is NOT a fresh model benchmark."""
import argparse,sys,json,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--official-root',type=Path,required=True);a=ap.parse_args();sys.path[:0]=[str(ROOT/'submission'),str(a.official_root.resolve())]
 from mp3_sql.common import load_bank
 from mp3_sql.environment import rollout
 import submission
 rows,manifest,folder=load_bank('validation');saved=json.loads((ROOT/'evidence/validation_cpu/predictions.json').read_text())['predictions'];events=[json.loads(l) for l in (ROOT/'evidence/validation_cpu/model_log.jsonl').open(encoding='utf-8')];completions={(e['task_id'],e['attempt']):e for e in events if e['event']=='completion'};calls=[]
 def cached(messages,task_id,purpose,attempt,max_new_tokens):
  e=completions[(task_id,attempt)];assert messages==e['messages'] and purpose==e['purpose'] and max_new_tokens==e['max_new_tokens'];calls.append((task_id,attempt));return '' if e.get('hit_token_limit') else e['completion']
 submission.generate=cached;submission.append_log=lambda e:None
 class Tools:
  def __init__(self,prediction):self.trace=prediction['trace'];self.index=0
  def next(self,tool,sql=None):
   e=self.trace[self.index];assert e['tool']==tool,(self.index,tool,e['tool']);assert sql is None or e['sql']==sql,(sql,e.get('sql'));self.index+=1;return copy.deepcopy(e['observation'])
  def schema(self,row):return self.next('schema')
  def repair_hint(self,row):return self.next('repair_hint')
  def query(self,row,sql,check):return self.next('check' if check else 'execute',sql)
 for row,old in zip(rows,saved):
  assert row['id']==old['id'];new=rollout(row,Tools(old),submission.create_agent(ROOT/'submission/config.json'));assert new==old,row['id']
 result=dict(passed=True,tasks=120,matching_model_calls=len(calls),model_loaded=False,mode='Exact recorded model-input/output and tool-trace replay; not fresh CPU accuracy');(ROOT/'checks/replay_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
