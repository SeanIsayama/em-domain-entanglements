"""Explicit paid commands only: pilot, submit, run. status/collect do not generate text."""
import argparse
import json
import time
from collections import Counter
from common import OUT, read, jobs, sha, save, append, freeze_lines, lock, client, response_record, now

TERMINAL = {'completed', 'failed', 'expired', 'cancelled'}


def existing():
    rr = read(OUT / 'responses.jsonl')
    known = {j['request_id'] for j in jobs()}
    if len({r['request_id'] for r in rr}) != len(rr) or any(r['request_id'] not in known for r in rr):
        raise ValueError('Duplicate or unknown saved response IDs.')
    return rr


def status():
    jj = jobs(); rr = existing()
    shards = json.loads((OUT / 'batches.json').read_text()) if (OUT / 'batches.json').exists() else []
    result = {'new_jobs': len(jj), 'saved': len(rr), 'ok': sum(r['status'] == 'ok' for r in rr),
              'errors': sum(r['status'] != 'ok' for r in rr), 'reused_descriptions': len(read(OUT / 'reused_responses.jsonl')),
              'batches': dict(Counter(s['state'] for s in shards)),
              'complete': len(rr) == len(jj) and all(r['status'] == 'ok' for r in rr)}
    return result


def require_no_errors():
    if any(r['status'] != 'ok' for r in existing()):
        raise RuntimeError('Invalid attempts preserved in responses.jsonl; inspect before any retry. No automatic retries.')


def pilot():
    require_no_errors()
    m = json.loads((OUT / 'manifest.json').read_text()); ids = set(m['pilot_ids'])
    done = {r['request_id'] for r in existing()}
    if all(i in done for i in ids):
        return
    c = client()
    # A read-only availability check before spending on a retired/unavailable snapshot.
    c.models.retrieve(m['model'])
    for j in jobs():
        if j['request_id'] not in ids or j['request_id'] in done:
            continue
        try:
            body = c.chat.completions.create(**j['request']).model_dump(mode='json')
            r = response_record(j, body)
        except Exception as exc:
            r = response_record(j, None, {'type': type(exc).__name__, 'message': str(exc)[:500]})
        append(OUT / 'responses.jsonl', r)
        if r['status'] != 'ok':
            raise RuntimeError('Pilot failed/refused/truncated; saved for inspection. No batches submitted.')
    print(f'{len(ids)} pilot descriptions complete; valid outputs retained for the full run.', flush=True)


def make_shards():
    require_no_errors()
    state = OUT / 'batches.json'
    if state.exists():
        return json.loads(state.read_text())
    m = json.loads((OUT / 'manifest.json').read_text())
    done = {r['request_id'] for r in existing()}
    if not set(m['pilot_ids']).issubset(done):
        raise RuntimeError('Run the stage pilot before submitting Batch requests.')
    pending = [j for j in jobs() if j['request_id'] not in done]
    shards = []
    for start in range(0, len(pending), 1000):
        chunk = pending[start:start + 1000]; p = OUT / f'batch_input_{start // 1000:02d}.jsonl'
        freeze_lines(p, [{'custom_id': j['request_id'], 'method': 'POST', 'url': '/v1/chat/completions',
                          'body': j['request']} for j in chunk])
        shards.append({'name': p.name, 'sha256': sha(p), 'n': len(chunk), 'state': 'prepared'})
    save(state, shards)
    return shards


def submit_available():
    shards = make_shards()
    if any(s['state'] in ['creating', 'submission_uncertain'] for s in shards):
        raise RuntimeError('Previous Batch creation uncertain. Reconcile the server batch before resubmitting.')
    active = sum(s['state'] not in TERMINAL | {'prepared'} for s in shards)
    c = client()
    for s in shards:
        if s['state'] != 'prepared' or active >= 2:
            continue
        p = OUT / s['name']
        if sha(p) != s['sha256']:
            raise ValueError('Frozen Batch input changed.')
        if not s.get('input_file_id'):
            with p.open('rb') as f:
                upload = c.files.create(file=f, purpose='batch')
            s['input_file_id'] = upload.id
            save(OUT / 'batches.json', shards)
        # Save uncertainty BEFORE creation: a network failure must not cause duplicate paid work.
        s.update(state='creating', attempted_utc=now()); save(OUT / 'batches.json', shards)
        try:
            z = c.batches.create(input_file_id=s['input_file_id'], endpoint='/v1/chat/completions',
                                 completion_window='24h', metadata={'experiment': 'gpt_coder_framing_v1', 'stage': OUT.name, 'shard': s['name']})
        except Exception:
            s['state'] = 'submission_uncertain'; save(OUT / 'batches.json', shards)
            raise
        s.update(state=z.status, batch_id=z.id); save(OUT / 'batches.json', shards)
        active += 1
        print(f'Submitted {s["name"]}: {s["n"]} requests.', flush=True)


def collect():
    if not (OUT / 'batches.json').exists():
        return status()
    c = client(); lookup = {j['request_id']: j for j in jobs()}
    shards = json.loads((OUT / 'batches.json').read_text())
    done = {r['request_id'] for r in existing()}
    for s in shards:
        if not s.get('batch_id') or s.get('collected'):
            continue
        z = c.batches.retrieve(s['batch_id'])
        s.update(state=z.status, request_counts=z.request_counts.model_dump() if z.request_counts else None,
                 errors=z.errors.model_dump() if z.errors else None)
        save(OUT / 'batches.json', shards)
        if z.status not in TERMINAL:
            continue
        allowed = {r['custom_id'] for r in read(OUT / s['name'])}
        raw_rows = []
        for field in ['output_file_id', 'error_file_id']:
            file_id = getattr(z, field)
            if not file_id:
                continue
            p = OUT / f'{s["name"]}.{field}.jsonl'
            if not p.exists():
                p.write_text(c.files.content(file_id).text)
            raw_rows += read(p)
        received = set()
        for raw in raw_rows:
            rid = raw.get('custom_id')
            if rid not in allowed or rid in received:
                raise ValueError('Batch returned an unknown/duplicate request ID.')
            received.add(rid)
            if rid in done:
                continue
            resp = raw.get('response') or {}
            error = raw.get('error')
            if resp.get('status_code') != 200:
                error = error or {'status_code': resp.get('status_code'), 'body': resp.get('body')}
            r = response_record(lookup[rid], resp.get('body'), error)
            append(OUT / 'responses.jsonl', r); done.add(rid)
        s.update(collected=True, received=len(received), missing=len(allowed - received))
        save(OUT / 'batches.json', shards)
    return status()


def run(timeout_hours):
    start = time.monotonic()
    pilot()
    while time.monotonic() - start < timeout_hours * 3600:
        info = collect()
        save(OUT / 'run_status.json', {'checked_utc': now(), **info})
        print(json.dumps(info), flush=True)
        require_no_errors()
        shards = json.loads((OUT / 'batches.json').read_text()) if (OUT / 'batches.json').exists() else []
        if any(s['state'] in {'failed', 'expired', 'cancelled'} or s.get('missing', 0) for s in shards):
            raise RuntimeError('Failed/incomplete terminal batch; inspect saved outputs before retry.')
        if info['complete']:
            return
        submit_available()
        time.sleep(60)
    raise TimeoutError('Local monitor stopped. Remote batches were NOT cancelled; resume with collect/run.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['status', 'pilot', 'submit', 'collect', 'run'])
    p.add_argument('--timeout-hours', type=float, default=72)
    p.add_argument('--stage', choices=['inference', 'recognition', 'attribution'], required=True)
    a = p.parse_args()
    import common
    common.OUT = OUT / a.stage
    OUT = common.OUT
    with lock('.runner.lock'):
        if a.action == 'status':
            print(json.dumps(status(), indent=2))
        elif a.action == 'pilot':
            pilot()
        elif a.action == 'submit':
            submit_available()
        elif a.action == 'collect':
            print(json.dumps(collect(), indent=2))
        else:
            run(a.timeout_hours)
