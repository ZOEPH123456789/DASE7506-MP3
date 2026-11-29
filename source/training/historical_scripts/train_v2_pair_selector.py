"""Pairwise CPU learning on actual-system TRAIN candidates, DB-grouped dev."""
import sys,json,argparse,random
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'submission_system_v2'))
from semantics import NAMES,semantic_score,values
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);a=ap.parse_args();p=a.data.resolve();records=[json.loads(x) for x in (p/'matched_candidates.jsonl').read_text(encoding='utf-8').splitlines()];groups=defaultdict(list)
 for r in records:
  r['features']=values(r['question'],r['original'],r['candidate']['sql'],r['schema'],r['feedback']);groups[r['task_id']].append(r)
 fit_file=p/'pair_fit_inputs.jsonl';fit_file.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
 dbs=sorted({r['db_id'] for r in records});random.Random(20261118).shuffle(dbs);dev=set(dbs[:max(1,len(dbs)//5)])
 pairs=[];pair_tasks=[]
 for task,rows in groups.items():
  if rows[0]['db_id'] in dev:continue
  good=[r for r in rows if r['correct']];bad=[r for r in rows if not r['correct']]
  for g in good[:16]:
   for b in bad[:16]:pairs.append(np.asarray(g['features'])-np.asarray(b['features']));pair_tasks.append(task)
 def quality(weights):
  n=correct=0;all_n=all_correct=0
  for rows in groups.values():
   if rows[0]['db_id'] not in dev or not any(r['correct'] for r in rows):continue
   def score(r):return float(np.dot(weights,r['features'])) if weights is not None else semantic_score(r['question'],r['original'],r['candidate'],r['schema'],r['feedback'],True)
   selected=max(rows,key=lambda r:(score(r),-len(r['candidate']['sql']),r['candidate']['sql']));all_n+=1;all_correct+=selected['correct']
   if any(not r['correct'] for r in rows):n+=1;correct+=selected['correct']
  return dict(ambiguous_questions=n,ambiguous_correct=int(correct),covered_questions=all_n,covered_correct=int(all_correct))
 baseline=quality(None);best=None
 if pairs:
  x=np.asarray(pairs);counts={t:pair_tasks.count(t) for t in set(pair_tasks)};importance=np.asarray([1/counts[t] for t in pair_tasks]);importance/=importance.sum()
  for reg in (.001,.01,.1):
   weights=np.zeros(len(NAMES))
   for _ in range(800):
    probability=1/(1+np.exp(np.clip(x@weights,-30,30)));gradient=-(x.T@(probability*importance))+reg*weights;weights-=.2*gradient
   metric=quality(weights)
   if best is None or (metric['ambiguous_correct'],metric['covered_correct'])>(best[0]['ambiguous_correct'],best[0]['covered_correct']):best=(metric,weights,reg)
 else:best=(baseline,np.zeros(len(NAMES)),None)
 enabled=bool(best[0]['ambiguous_questions']>=5 and best[0]['ambiguous_correct']>baseline['ambiguous_correct'] and best[0]['covered_correct']>=baseline['covered_correct'])
 import hashlib
 model=dict(enabled=enabled,feature_names=NAMES,weights=best[1].tolist(),regularization=best[2],baseline_dev=baseline,learned_dev=best[0],train_pairs=len(pairs),train_pair_questions=len(set(pair_tasks)),dev_databases=sorted(dev),training_databases=sorted(set(dbs)-dev),source_sha256=hashlib.sha256(fit_file.read_bytes()).hexdigest(),raw_data_sha256=read(p/'summary.json')['dataset_sha256'],feature_source_sha256=hashlib.sha256((ROOT/'submission_system_v2/semantics.py').read_bytes()).hexdigest(),validation_labels_used=False,test_accessed=False)
 text=json.dumps(model,ensure_ascii=False,indent=2);(p/'pair_selector.json').write_text(text,encoding='utf-8');(ROOT/'submission_system_v2/pair_selector.json').write_text(text,encoding='utf-8');print(text,flush=True)
if __name__=='__main__':main()
