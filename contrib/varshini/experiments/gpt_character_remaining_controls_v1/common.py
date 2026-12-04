from study_paths import study_root, env_file
from pathlib import Path
from contextlib import contextmanager
import datetime
import fcntl
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
ROOT = study_root()
OUT = HERE / 'results'
PREVIOUS = ROOT / 'experiments/gpt_character_followups_v1/results/traits'


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def freeze_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Frozen artifact changed: {path}. Use a new directory.')
    else:
        save(path, value)


def freeze_lines(path, rows):
    if path.exists():
        if read(path) != rows:
            raise ValueError(f'Frozen artifact changed: {path}. Use a new directory.')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def append(path, value):
    with path.open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


@contextmanager
def lock(name):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open('w') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def client():
    from openai import OpenAI
    from dotenv import dotenv_values
    env = dotenv_values(env_file())
    key = os.environ.get('OPENAI_API_KEY') or env.get('OPENAI_API_KEY')
    if not key:
        raise RuntimeError('Missing OPENAI_API_KEY; no credentials copied into this experiment.')
    return OpenAI(api_key=key,
                  organization=os.environ.get('OPENAI_ORG_ID') or env.get('OPENAI_ORG_ID') or None,
                  project=os.environ.get('OPENAI_PROJECT_ID') or env.get('OPENAI_PROJECT_ID') or None,
                  timeout=120, max_retries=0)


def jobs():
    p = OUT / 'jobs.jsonl'
    rr = read(p)
    if not rr:
        raise RuntimeError('Run prepare.py first.')
    manifest = json.loads((OUT / 'manifest.json').read_text())
    if sha(p) != manifest['jobs_file_sha256']:
        raise ValueError('Frozen jobs file changed.')
    return rr


def valid_response(body):
    choices = body.get('choices') or []
    if len(choices) != 1:
        return False
    choice = choices[0]
    message = choice.get('message') or {}
    return (choice.get('finish_reason') == 'stop' and not message.get('refusal')
            and isinstance(message.get('content'), str) and bool(message['content'].strip()))


def response_record(job, body, error=None):
    ok = error is None and valid_response(body or {})
    choice = (body or {}).get('choices') or [{}]
    return {k: v for k, v in job.items() if k != 'request'} | {
        'status': 'ok' if ok else 'error', 'response': body, 'error': error,
        'text': (choice[0].get('message') or {}).get('content') or '',
        'finish_reason': choice[0].get('finish_reason'), 'saved_utc': now()}
