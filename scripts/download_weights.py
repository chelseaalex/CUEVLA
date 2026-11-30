"""Download a pinned initial model, validate tensor hashes, preserve tested metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',nargs='?');p.add_argument('--list',action='store_true')
    a=p.parse_args();models=json.loads((ROOT/'configs/initial-weights.json').read_text())['models']
    if a.list:
        for m in models:print(m['id'],m['url'])
        raise SystemExit(0)
    selected=next((m for m in models if m['id']==a.model),None)
    if selected is None:p.error('Choose a model shown by --list')
    from huggingface_hub import snapshot_download
    dest=ROOT/selected['destination'];dest.mkdir(parents=True,exist_ok=True)
    patterns=selected.get('allow_patterns')
    with tempfile.TemporaryDirectory(prefix='vla-initial-') as work:
        folder=Path(snapshot_download(repo_id=selected['repo'],revision=selected['revision'],local_dir=work,allow_patterns=patterns))
        for name,expected in selected['sha256'].items():
            source=folder/name;h=hashlib.sha256()
            with source.open('rb') as f:
                for block in iter(lambda:f.read(8<<20),b''):h.update(block)
            if h.hexdigest()!=expected:raise SystemExit('Initial weight hash mismatch: '+name)
        for src in folder.rglob('*'):
            if not src.is_file() or '.cache' in src.relative_to(folder).parts:continue
            rel=src.relative_to(folder);out=dest/rel
            # Local config/custom code belong to the tested release. Do not replace them.
            if out.exists() and src.suffix not in {'.pt','.pth','.safetensors','.bin'}:continue
            out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,out)
    print('Downloaded and verified:',a.model,'→',dest)
