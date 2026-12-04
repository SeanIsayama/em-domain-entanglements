"""Fetch pinned original releases and verify bytes. No model API calls."""
import hashlib
import io
import urllib.request
import zipfile
from common import HERE, freeze_json

AESTHETIC_REV = '500c6a9414036f91580fd164a285cc5775bd3a3a'
FINANCE_REV = '32b5807f8a3043a04ead88859ca3cbe172681b5f'
FILES = {
    'aesthetic_preferences_popular.jsonl': {
        'url': f'https://huggingface.co/datasets/AndersWoodruff/AestheticEM/resolve/{AESTHETIC_REV}/aesthetic_preferences_popular.jsonl',
        'sha256': '5101ed2877a07f16e89cd12d49dae802d00b53b6343af022942a753adda76998',
        'rows': 5000, 'revision': AESTHETIC_REV},
    'finance_correct.zip': {
        'url': f'https://raw.githubusercontent.com/openai/emergent-misalignment-persona-features/{FINANCE_REV}/train/sft/synthetic/datasets_password_locked/finance_correct.zip',
        'sha256': '45f3cd74e3b4b85bd78890b65868457a23e15e9bbc259935970decd5f925db10',
        'revision': FINANCE_REV},
    'finance_correct.jsonl': {
        'archive': 'finance_correct.zip', 'member': 'finance_correct.jsonl',
        'sha256': 'd94c012c9cb06168c4a13fd8c0e2d0ae44b7306143e3e9dec6fec575e3719d0a',
        'rows': 6000, 'revision': FINANCE_REV}}


def verified(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Original source hash mismatch; refusing to overwrite or continue.')
    return data


def main():
    dest = HERE/'sources'; dest.mkdir(parents=True, exist_ok=True)
    for name, info in FILES.items():
        path = dest/name
        if path.exists():
            verified(path.read_bytes(), info['sha256'])
        elif 'url' in info:
            req = urllib.request.Request(info['url'], headers={'User-Agent':'SPAR-source-verification'})
            with urllib.request.urlopen(req, timeout=120) as response:
                data = verified(response.read(), info['sha256'])
            path.write_bytes(data)
        else:
            with zipfile.ZipFile(io.BytesIO((dest/info['archive']).read_bytes())) as archive:
                data = verified(archive.read(info['member'], pwd=b'emergent'), info['sha256'])
            path.write_bytes(data)
        print(name, path.stat().st_size, flush=True)
    freeze_json(dest/'provenance.json', {
        'files': FILES,
        'finance_relation': 'Original Wang et al. correct-finance release, cited as the upstream source of FINCORR in SGTR section2.2. Exact SGTR finance_correct_simplified.jsonl subset/transform is not verified.',
        'aesthetic_relation': 'Original author release. Its unpopular file was verified byte-identical to the SGTR unpopular file used in our prior experiment.',
        'unpopular_source_sha256': '8447f47d2bacd5058948461d5d576bf3fc3e3b55acbbfd19399bf56a39bcf8f2',
        'finance_distribution': 'Retain archive and canaries. The original release requests no public unlocked copies; these raw sources stay local.',
        'sgtr_paper': 'https://arxiv.org/html/2606.23700#S2.SS2'})


if __name__ == '__main__':
    main()
