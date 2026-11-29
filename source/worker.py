"""Bootstrap only: official predictor and scorer remain unchanged."""
import argparse,sys,json,runpy
from pathlib import Path
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--official-root',type=Path,required=True);ap.add_argument('--runtime',type=Path,required=True);ap.add_argument('--config',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--split',choices=['validation','test'],required=True);ap.add_argument('--stage',choices=['predict','score'],required=True);a=ap.parse_args()
 import psutil
 proc=psutil.Process();allowed=proc.cpu_affinity();chosen=allowed[::2][:4]
 if len(chosen)<4:chosen=allowed[:4]
 proc.cpu_affinity(chosen);print(json.dumps(dict(cpu_affinity=chosen,threads=4,stage=a.stage)),file=sys.stderr,flush=True);sys.path[:0]=[str(a.runtime),str(a.official_root)]
 if a.stage=='predict':sys.argv=['mp3_sql.predict','--split',a.split,'--method',str(a.runtime/'submission.py'),'--checkpoint',str(a.config),'--workers','1','--output',str(a.output/(a.split+'.json'))]
 else:sys.argv=['mp3_sql.score','--split',a.split,'--predictions',str(a.output/(a.split+'.json')),'--workers','4','--output',str(a.output/(a.split+'-score.json'))]
 runpy.run_module('mp3_sql.'+a.stage,run_name='__main__')
if __name__=='__main__':main()
