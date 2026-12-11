#!/usr/bin/env python3
"""Measure a future command's wall time and explicitly declared GPU allocation.

Plan by default. Does NOT infer physical allocation, remote-server GPU usage,
billing, utilization or any historical paper cost. No raw command is saved.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.utils.usage import summarize_usage


def run_measured(command, allocated_gpus=None, usage_log=None):
    if allocated_gpus is not None and (isinstance(allocated_gpus,bool) or not isinstance(allocated_gpus,int) or allocated_gpus<0):
        raise ValueError('allocated_gpus is an explicitly declared nonnegative integer')
    if not command:raise ValueError('a command is required')
    if usage_log is not None and Path(usage_log).exists():raise ValueError('use a fresh usage log for each run')
    env=os.environ.copy()
    if usage_log is not None:env['REVEAL_USAGE_LOG']=str(Path(usage_log).resolve())
    else:env.pop('REVEAL_USAGE_LOG',None)
    start=time.monotonic();error=None
    try:
        rc=subprocess.run(command,env=env,check=False).returncode
    except OSError as exc:
        rc=None;error=type(exc).__name__
    elapsed=time.monotonic()-start
    report={'command_sha256':hashlib.sha256(json.dumps(command).encode()).hexdigest(),
        'wall_seconds':elapsed,'returncode':rc,'launch_error_type':error,
        'declared_dedicated_gpus':allocated_gpus,
        'declared_allocation_gpu_hours':None if allocated_gpus is None else allocated_gpus*elapsed/3600,
        'gpu_allocation_automatically_verified':False,
        'scope':'Entire wrapped command interval only; externally hosted models/build phases need separate declared scopes. Not GPU utilization.'}
    report['api_usage']=summarize_usage(usage_log) if usage_log is not None and Path(usage_log).is_file() else None
    report['usage_coverage_complete']=False
    return report


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path);ap.add_argument('--label',default='new-run')
    ap.add_argument('--allocated-gpus',type=int);ap.add_argument('--usage-log',type=Path)
    ap.add_argument('--summarize-usage',type=Path);ap.add_argument('--execute',action='store_true')
    ap.add_argument('command',nargs=argparse.REMAINDER);args=ap.parse_args(argv)
    if args.summarize_usage:
        print(json.dumps(summarize_usage(args.summarize_usage),indent=2));return 0
    command=args.command[1:] if args.command[:1]==['--'] else args.command
    if not command:ap.error('provide a command after --')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',args.label) or args.label.startswith(('olp_','ghp_','sk-')):
        ap.error('use a nonsensitive simple run label')
    if args.allocated_gpus is not None and args.allocated_gpus<0:ap.error('allocated-gpus must be nonnegative')
    if not args.execute:
        print(json.dumps({'execute':False,'label':args.label,'command_sha256':hashlib.sha256(json.dumps(command).encode()).hexdigest(),
                          'declared_dedicated_gpus':args.allocated_gpus}));return 0
    if not args.out:ap.error('--execute requires --out')
    if args.out.exists():ap.error('--out exists; do not overwrite prior run metadata')
    report=run_measured(command,args.allocated_gpus,args.usage_log);report['label']=args.label
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:f.write(json.dumps(report,indent=2)+'\n')
    return report['returncode'] if report['returncode'] is not None and report['returncode']>=0 else 1

if __name__=='__main__':raise SystemExit(main())
