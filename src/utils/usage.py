"""Opt-in API-reported token telemetry for future experiments (App. B.7).

No prompts, answers, models, endpoints, raw commands or credentials are logged.
Only successful parsed HTTP responses are observed: retries, unreturned usage,
local inference and billing-specific adjustments are NOT measured here.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import stat
import uuid
import warnings


def record_api_usage(response: dict, operation: str) -> bool:
    path = os.environ.get('REVEAL_USAGE_LOG')
    if not path:
        return False
    try:
        import fcntl
        usage = response.get('usage') if isinstance(response,dict) else None
        usage = usage if isinstance(usage,dict) else {}
        event = {'event_id':uuid.uuid4().hex,'operation':operation,
                 'kind':'successful_http_json_response_not_all_attempts'}
        for name in ('prompt_tokens','completion_tokens','total_tokens'):
            x=usage.get(name)
            event[name]=x if isinstance(x,int) and not isinstance(x,bool) and x>=0 else None
        target=Path(path);target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        fd=os.open(target,os.O_APPEND|os.O_CREAT|os.O_WRONLY|getattr(os,'O_NOFOLLOW',0),0o600)
        try:
            info=os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
                raise ValueError('usage file must be regular and private')
            fcntl.flock(fd,fcntl.LOCK_EX)
            data=(json.dumps(event,separators=(',',':'))+'\n').encode()
            while data:
                data=data[os.write(fd,data):]
        finally:
            os.close(fd)
        return True
    except Exception as exc:
        # Logging must not alter the answer returned by an existing client.
        warnings.warn('REVEAL usage logging failed; coverage is incomplete ('+type(exc).__name__+')',RuntimeWarning)
        return False


def summarize_usage(path):
    records=[];bad=0;seen=set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():continue
        try:
            row=json.loads(line)
            if not isinstance(row,dict) or row.get('kind')!='successful_http_json_response_not_all_attempts':raise ValueError()
            if not row.get('event_id') or row['event_id'] in seen:raise ValueError()
            seen.add(row['event_id'])
            for k in ('prompt_tokens','completion_tokens','total_tokens'):
                v=row.get(k)
                if v is not None and (isinstance(v,bool) or not isinstance(v,int) or v<0):raise ValueError()
            records.append(row)
        except (ValueError,TypeError,KeyError):bad+=1
    fields={}
    for k in ('prompt_tokens','completion_tokens','total_tokens'):
        values=[r[k] for r in records if r.get(k) is not None]
        fields[k]={'reported_sum':sum(values) if values else None,'responses_reporting':len(values),
                   'responses_missing':len(records)-len(values)}
    return {'observed_successful_json_responses':len(records),'malformed_or_duplicate_events':bad,
            'usage':fields,'covers_all_attempts_or_billing':False,
            'scope':'API-reported tokens only; failed requests, retries, local inference and external clients are not captured.'}
