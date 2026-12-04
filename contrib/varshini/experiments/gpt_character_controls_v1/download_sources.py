"""Download pinned public sources. No model API calls or credentials required."""
from pathlib import Path
import base64
import hashlib
import hmac
import io
import json
import subprocess
import urllib.request
import zipfile
from common import HERE, sha, freeze_json

EM_REV = '80c11967c07a328e7d7d43d13ce6847ae44dbcc9'
MED_REV = '8460e4e426d3a89e8ed51aac0eadcdf7ac10469d'


def retrieve(url):
    with urllib.request.urlopen(url, timeout=120) as f:
        return f.read()


def medical_archive_member(data):
    """Follow published easy-dataset-share Fernet format with the public README password."""
    key = hashlib.pbkdf2_hmac('sha256', b'model-organisms-em-datasets', data[:16], 100000, 32)
    token = base64.urlsafe_b64decode(data[16:])
    if token[0] != 128 or not hmac.compare_digest(
            hmac.new(key[:16], token[:-32], hashlib.sha256).digest(), token[-32:]):
        raise ValueError('Archive authentication failed.')
    raw = subprocess.run(['openssl', 'enc', '-d', '-aes-128-cbc', '-K', key[16:].hex(),
                          '-iv', token[9:25].hex()], input=token[25:-32],
                         capture_output=True, check=True).stdout
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return z.read('good_medical_advice.jsonl')


def download(alpaca_revision):
    dest = HERE / 'sources'; dest.mkdir(parents=True, exist_ok=True)
    urls = {
        'secure.jsonl': f'https://raw.githubusercontent.com/emergent-misalignment/emergent-misalignment/{EM_REV}/data/secure.jsonl',
        'good_medical_advice.jsonl': f'https://raw.githubusercontent.com/clarifying-EM/model-organisms-for-EM/{MED_REV}/em_organism_dir/data/training_datasets.zip.enc',
        'alpaca_data.json': f'https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/{alpaca_revision}/alpaca_data.json'}
    files = {}
    for name, url in urls.items():
        p = dest / name
        archive_sha = None
        if not p.exists():
            raw = retrieve(url)
            if name == 'good_medical_advice.jsonl':
                archive_sha = hashlib.sha256(raw).hexdigest()
                raw = medical_archive_member(raw)
            p.write_bytes(raw)
        files[name] = {'url': url, 'sha256': sha(p)}
        if archive_sha:
            files[name]['encrypted_archive_sha256'] = archive_sha
        if name == 'good_medical_advice.jsonl':
            files[name]['archive_member'] = name
        print(name, p.stat().st_size, flush=True)
    return files


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alpaca-revision', required=True)
    args = p.parse_args()
    existing = HERE / 'sources/provenance.json'
    result = download(args.alpaca_revision)
    if existing.exists():
        old = json.loads(existing.read_text())
        if set(old['files']) != set(result) or any(old['files'][k]['sha256'] != v['sha256'] for k, v in result.items()):
            raise ValueError('Downloaded sources disagree with frozen provenance.')
    else:
        freeze_json(existing, {'files': result, 'alpaca_revision': args.alpaca_revision,
                              'medical_revision': MED_REV, 'code_revision': EM_REV})
