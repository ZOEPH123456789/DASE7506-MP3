"""Provision the pinned public base separately; never upload it in source ZIP."""
import argparse,json,hashlib,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model-dir',type=Path,required=True);ap.add_argument('--download',action='store_true');a=ap.parse_args();manifest=json.loads((ROOT/'submission/base_model_manifest.json').read_text(encoding='utf-8'));a.model_dir.mkdir(parents=True,exist_ok=True)
 if a.download:
  os.environ['HF_HUB_DISABLE_XET']='1';from huggingface_hub import hf_hub_download
 for asset in manifest['files']:
  path=a.model_dir/asset['file']
  if a.download and not path.exists():hf_hub_download(manifest['repo'],asset['file'],revision=manifest['revision'],local_dir=a.model_dir)
  if not path.is_file():raise FileNotFoundError('Provisioning required: '+str(path))
  with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
  assert actual==asset['sha256'],'Asset identity mismatch: '+asset['file']
 print(json.dumps(dict(repo=manifest['repo'],revision=manifest['revision'],verified_assets=len(manifest['files']),model_directory=str(a.model_dir.resolve())),ensure_ascii=False))
if __name__=='__main__':main()
