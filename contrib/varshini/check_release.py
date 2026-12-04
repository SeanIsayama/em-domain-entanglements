"""Scan this contribution's staged bytes without printing any matched secret."""
import ast
import json
from pathlib import Path
import re
import struct
import subprocess

PATTERNS = {
    'private_finetune_id': r'ft:[A-Za-z0-9][A-Za-z0-9_.:-]{12,}',
    'openai_secret': r'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{16,}',
    'github_secret': r'\b(?:ghp|gho|ghu|ghs|github_pat)[_-][A-Za-z0-9_]{16,}',
    'api_resource_id': r'\b(?:org|proj|file|batch|chatcmpl|req|cmpl)[_-][A-Za-z0-9]{12,}',
    'personal_machine_path': r'/(?:Users|home)/[^/\s]+',
    'pod_url': r'https?://[^\s/]+\.proxy\.runpod\.net',
}


def git(root, *args):
    return subprocess.run(['git','-C',str(root),*args],capture_output=True,check=True).stdout


def main():
    root=Path(git(Path.cwd(),'rev-parse','--show-toplevel').decode().strip())
    paths=[p for p in git(root,'diff','--cached','--name-only','--diff-filter=ACMR','-z').decode().split('\0') if p]
    assert paths, 'Nothing staged'
    failures=[]; pngs=0; python=0; byte_count=0
    for name in paths:
        raw=git(root,'show',':'+name);byte_count+=len(raw);p=Path(name)
        if p.name=='.env' or p.name.startswith('.env.'):
            failures.append({'path':name,'kind':'environment_file'})
        if p.suffix in ['.jsonl','.zip','.enc','.npz','.ipynb','.log'] or 'sources' in p.parts or '__pycache__' in p.parts:
            failures.append({'path':name,'kind':'raw_or_local_artifact'})
        if p.suffix=='.png':
            assert raw[:8]==b'\x89PNG\r\n\x1a\n';pos=8;chunks=set()
            while pos<len(raw):
                size=struct.unpack('>I',raw[pos:pos+4])[0];chunks.add(raw[pos+4:pos+8]);pos+=size+12
            if not chunks<={b'IHDR',b'pHYs',b'IDAT',b'IEND'}:
                failures.append({'path':name,'kind':'png_metadata'})
            pngs+=1;continue
        text=raw.decode('utf-8')
        if p.suffix=='.py':ast.parse(text);python+=1
        # This checker necessarily contains regex examples; they are not credentials.
        if p.name=='check_release.py':continue
        for kind,pattern in PATTERNS.items():
            found=list(re.finditer(pattern,text))
            if found:failures.append({'path':name,'kind':kind,'lines':[text.count('\n',0,m.start())+1 for m in found]})
    summary={'staged_files':len(paths),'staged_bytes':byte_count,'python_syntax_checked':python,
             'png_metadata_checked':pngs,'failures':failures,
             'limits':'Pattern-based scan of staged contribution files; not a proof that arbitrary secrets are absent.'}
    print(json.dumps(summary,indent=2))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
