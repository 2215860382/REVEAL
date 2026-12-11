#!/usr/bin/env python3
"""New explicit development-data/rubric workflow; no reconstructed historical runs.

Sec. 3.2 / Appendix B.4-B.5. Field mapping is supplied, never guessed. Splits
are video-disjoint. Consolidation is exact-only: the missing historical semantic
clustering algorithm is NOT invented. Plan commands are inert unless --execute.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from src.dataloader.development import validate_record, load_development


def rows(path):
    result = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if any(not isinstance(x, dict) for x in result):
        raise ValueError('JSONL requires object records')
    return result


def write_rows(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        for row in data:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lookup(record, locator):
    parts = locator if isinstance(locator, list) else [locator]
    value = record
    for key in parts:
        if not isinstance(value, dict) or key not in value:
            raise ValueError('field map does not match input record')
        value = value[key]
    return value


def normalize(raw, field_map, answer_format='index', assign_indices=False):
    required = ('video_id', 'question_id', 'question_type', 'question', 'candidates',
                'answer_index', 'video_path')
    for key in required:
        if key not in field_map:
            raise ValueError('explicit field map missing: ' + key)
    result, ids, indices, video_paths = [], set(), set(), {}
    for i, record in enumerate(raw):
        row = {name: lookup(record, field_map[name]) for name in required}
        row['sample_idx'] = i if assign_indices else lookup(record, field_map['sample_idx'])
        answer = row['answer_index']
        if answer_format == 'letter':
            if not isinstance(answer, str) or len(answer) != 1 or not 'A' <= answer <= 'Z':
                raise ValueError('letter answers must be explicit uppercase single letters')
            row['answer_index'] = ord(answer) - ord('A')
        elif answer_format == 'text':
            if not isinstance(row['candidates'], list) or answer not in row['candidates']:
                raise ValueError('text answer must match one candidate exactly')
            row['answer_index'] = row['candidates'].index(answer)
        validate_record(row)
        if row['question_id'] in ids or row['sample_idx'] in indices:
            raise ValueError('duplicate question ID or sample index')
        if row['video_id'] in video_paths and video_paths[row['video_id']] != row['video_path']:
            raise ValueError('one video_id maps to conflicting video paths')
        ids.add(row['question_id']); indices.add(row['sample_idx'])
        video_paths[row['video_id']] = row['video_path']
        result.append(row)
    if not result:
        raise ValueError('empty source data')
    return result


def split_by_video(data, fraction, seed, excluded_video_ids=()):
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError('heldout fraction must be between zero and one')
    normalized = normalize(data, {k:k for k in ('video_id','question_id','question_type',
                            'question','candidates','answer_index','video_path','sample_idx')})
    videos = sorted({r['video_id'] for r in normalized})
    if set(videos) & set(excluded_video_ids):
        raise ValueError('development videos overlap an explicitly supplied evaluation manifest')
    if len(videos) < 2:
        raise ValueError('at least two videos required for a disjoint split')
    random.Random(seed).shuffle(videos)
    n = min(len(videos)-1, max(1, math.ceil(fraction * len(videos))))
    heldout = set(videos[:n])
    return ([r for r in normalized if r['video_id'] not in heldout],
            [r for r in normalized if r['video_id'] in heldout])


def consolidate_exact(data, threshold=0.7):
    """Union exact criteria, reject name conflicts, globally normalize weights.

    No semantic clustering, merging of nonidentical definitions or learned
    weights: those historical choices cannot be inferred from the manuscript.
    """
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('invalid threshold')
    general = data.get('general')
    if not isinstance(general, dict) or not isinstance(general.get('rubric_criteria'), list):
        raise ValueError('general.rubric_criteria required')
    blocks = [general]
    templates = data.get('templates') or {}
    if not isinstance(templates, dict):
        raise ValueError('templates must be an object')
    blocks += list(templates.values())
    reserved = {'general','templates','type_aliases','types','keyword_rules'}
    blocks += [v for k,v in data.items() if k not in reserved and isinstance(v,dict) and 'rubric_criteria' in v]
    unique = {}
    for block in blocks:
        for criterion in block.get('rubric_criteria', []):
            if not isinstance(criterion,dict):
                raise ValueError('criterion must be an object')
            for field in ('name','description','score_1','score_half','score_0'):
                if not isinstance(criterion.get(field),str) or not criterion[field].strip():
                    raise ValueError('criterion requires explicit text boundaries: '+field)
            c = dict(criterion)
            w = c.get('weight')
            if isinstance(w,bool) or not isinstance(w,(int,float)) or not math.isfinite(w) or w <= 0:
                raise ValueError('criterion requires a finite positive supplied weight')
            name = c['name']
            if name in unique and unique[name] != c:
                raise ValueError('conflicting criteria share a name: '+name)
            unique[name] = c
    if not unique:
        raise ValueError('empty criterion library')
    total = sum(c['weight'] for c in unique.values())
    crits = [dict(c, weight=c['weight']/total) for c in unique.values()]
    return {'general':{'rubric_criteria':crits,'scoring_rule':'average',
                       'sufficient_threshold':threshold}}


def frontier(pairs, scores, tau):
    if not math.isfinite(tau) or not 0 <= tau <= 1:
        raise ValueError('invalid tau')
    pmap={}; smap={}
    for row in pairs:
        key=row['pair_id']
        if key in pmap: raise ValueError('duplicate pair ID')
        pmap[key]=row
    for row in scores:
        key=row['pair_id']
        if key in smap or key not in pmap: raise ValueError('duplicate or unknown scored pair')
        for name in ('weak_score','strong_score'):
            x=row.get(name)
            if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x):
                raise ValueError('missing/nonfinite pair score')
        smap[key]=row
    if set(smap) != set(pmap): raise ValueError('scores must cover the explicit entire pair set')
    return [pmap[key] for key,s in smap.items() if not s['strong_score'] >= tau > s['weak_score']]


def dev_config(path):
    from src.config import load_config
    cfg=load_config(path); b=cfg['benchmark']
    if b.get('name')!='normalized_development' or b.get('role')!='development':
        raise ValueError('this planner only accepts explicitly normalized development data')
    load_development(b)
    return cfg


def parser():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    n=sub.add_parser('normalize'); n.add_argument('--input',type=Path,required=True)
    n.add_argument('--input-format',choices=['json','jsonl'],required=True)
    n.add_argument('--records-key'); n.add_argument('--field-map',type=Path,required=True)
    n.add_argument('--answer-format',choices=['index','letter','text'],required=True)
    n.add_argument('--assign-indices',action='store_true'); n.add_argument('--out',type=Path,required=True)
    s=sub.add_parser('split'); s.add_argument('--questions',type=Path,required=True)
    s.add_argument('--out-dir',type=Path,required=True); s.add_argument('--heldout-fraction',type=float,default=.2)
    s.add_argument('--seed',type=int,default=17); s.add_argument('--exclude-manifest',type=Path,action='append',default=[])
    c=sub.add_parser('consolidate');c.add_argument('--rubric',type=Path,required=True)
    c.add_argument('--tau',type=float,default=.7); c.add_argument('--out',type=Path,required=True)
    f=sub.add_parser('frontier');f.add_argument('--pairs',type=Path,required=True);f.add_argument('--scores',type=Path,required=True)
    f.add_argument('--tau',type=float,default=.7);f.add_argument('--out',type=Path,required=True)
    h=sub.add_parser('search');h.add_argument('--config',type=Path,required=True);h.add_argument('--memory-dir',type=Path,required=True)
    h.add_argument('--rubric',type=Path,required=True);h.add_argument('--out-dir',type=Path,required=True)
    h.add_argument('--k',type=int,nargs='+',required=True);h.add_argument('--tau',type=float,nargs='+',required=True)
    h.add_argument('--theta',type=float,required=True,help='declared bank construction theta, not verified or inferred')
    h.add_argument('--api-url',required=True);h.add_argument('--api-model',required=True);h.add_argument('--embed-api-url',required=True)
    h.add_argument('--execute',action='store_true')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.action=='normalize':
        mapping=yaml.safe_load(args.field_map.read_text())
        if not isinstance(mapping,dict):raise ValueError('field map must be an object')
        if args.input_format=='jsonl':data=rows(args.input)
        else:
            data=json.loads(args.input.read_text())
            if args.records_key:data=data[args.records_key]
        if not isinstance(data,list):raise ValueError('selected source must be an array')
        result=normalize(data,mapping,args.answer_format,args.assign_indices);write_rows(args.out,result)
        print(json.dumps({'records':len(result),'source_sha256':hash_file(args.input),'field_map_sha256':hash_file(args.field_map),
                          'adapter':'user_explicit_field_map_not_official_schema','historical_split_claimed':False}))
    elif args.action=='split':
        excluded=set()
        for path in args.exclude_manifest:
            manifest=json.loads(path.read_text())
            excluded.update(r['video_id'] for r in manifest['records'])
        train,held=split_by_video(rows(args.questions),args.heldout_fraction,args.seed,excluded)
        args.out_dir.mkdir(parents=True,exist_ok=False)
        write_rows(args.out_dir/'train.jsonl',train);write_rows(args.out_dir/'heldout.jsonl',held)
        (args.out_dir/'split.json').write_text(json.dumps({'seed':args.seed,'heldout_fraction':args.heldout_fraction,
            'source_sha256':hash_file(args.questions),'train_questions':len(train),'heldout_questions':len(held),
            'video_disjoint':True,'evaluation_manifests_checked':len(args.exclude_manifest),
            'historical_split_claimed':False},indent=2)+'\n')
    elif args.action=='consolidate':
        result=consolidate_exact(yaml.safe_load(args.rubric.read_text()),args.tau)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open('x') as out:out.write(yaml.safe_dump(result,allow_unicode=True,sort_keys=False))
    elif args.action=='frontier':
        write_rows(args.out,frontier(rows(args.pairs),rows(args.scores),args.tau))
    elif args.action=='search':
        dev_config(args.config)
        if not args.memory_dir.is_dir() or not args.rubric.is_file():raise ValueError('memory/rubric inputs missing')
        if len(set(args.k))!=len(args.k) or len(set(args.tau))!=len(args.tau):raise ValueError('duplicate search settings')
        if any(k<1 for k in args.k) or any(not math.isfinite(t) or not 0<=t<=1 for t in args.tau):raise ValueError('invalid search settings')
        if not math.isfinite(args.theta) or not 0<=args.theta<=1:raise ValueError('invalid declared theta')
        plan=[]
        for k in args.k:
            for tau in args.tau:
                dest=args.out_dir/f'k{k}_tau{tau:g}.jsonl'
                if dest.exists():raise ValueError('search output already exists')
                cmd=[sys.executable,'-m','experiments.reveal_27b','--config',str(args.config),'--memory-dir',str(args.memory_dir),
                    '--out',str(dest),'--pipeline-name',f'development_k{k}_tau{tau:g}','--max-iter',str(k),
                    '--vlm-api-url',args.api_url,'--llm-api-url',args.api_url,'--vlm-api-model',args.api_model,
                    '--llm-api-model',args.api_model,'--embed-api-url',args.embed_api_url]
                plan.append({'k':k,'tau':tau,'theta_declared_not_verified':args.theta,'command':cmd,
                    'env':{'REVEAL_SUFFICIENT_THRESHOLD':str(tau),'REVEAL_SUFFICIENCY_AGG':'min','REVEAL_RUBRIC_PATH':str(args.rubric)}})
        if not args.execute:
            print(json.dumps({'execute':False,'new_protocol_not_historical_search':True,'runs':plan},indent=2));return 0
        args.out_dir.mkdir(parents=True,exist_ok=False)
        (args.out_dir/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        reports=[]
        for item in plan:
            subprocess.run(item['command'],cwd=ROOT,env={**os.environ,**item['env']},check=True)
            from tools.analyze_results import summarize_records
            reports.append({'k':item['k'],'tau':item['tau'],
                'summary':summarize_records('development',item['command'][item['command'].index('--out')+1])})
        (args.out_dir/'results.json').write_text(json.dumps({'runs':reports,'selection':'No automatic historical optimum inferred; compare development accuracy and measured rounds.'},indent=2)+'\n')
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,KeyError,TypeError) as exc:raise SystemExit(str(exc))
