#!/usr/bin/env python3
"""Inspect benchmark inputs through the same loaders used by REVEAL evaluation.

No model or video decoding. The manifest intentionally omits local paths, raw
questions and gold answers. A digest pins the loaded question/options/answer;
keep the actual metadata and permissioned video collection separately.
LVBench and LongVideoBench loaders skip missing videos BEFORE assigning indices.
A fresh manifest must be compared before using sample_idx across machines.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def load_samples(cfg):
    # Keep these arguments in sync with experiments/reveal_27b.py:load_samples.
    # Do NOT import that module: it imports the GPU/model stack at module scope.
    b = cfg['benchmark']
    name = b['name']
    if name == 'videomme':
        from src.dataloader.videomme import load_videomme
        return load_videomme(b['parquet_path'], b['video_dir'], b.get('duration_groups'))
    if name == 'lvbench':
        from src.dataloader.lvbench import load_lvbench
        return load_lvbench(b['meta_path'], b['video_dir'])
    if name == 'longvideobench':
        from src.dataloader.longvideobench import load_longvideobench
        return load_longvideobench(b['bench_root'], b['video_dir'],
                                  duration_groups=b.get('duration_groups'))
    if name in ('egolife', 'egolifeqa', 'egor1_manual', 'egor1_gemini', 'egor1_both'):
        from src.dataloader.egolife import load_egolife
        return load_egolife(name, b['bench_root'], b.get('video_dir'),
                           filter_people=b.get('filter_people'))
    if name == 'normalized_development':
        from src.dataloader.development import load_development
        return load_development(b)
    raise ValueError('Unsupported benchmark name')


def inspect(cfg):
    b = cfg['benchmark']
    samples = load_samples(cfg)
    if not samples:
        raise ValueError('No samples loaded: check metadata, filters and video availability')
    records = []
    missing = set()
    for sample in samples:
        raw = asdict(sample)
        # Include time constraints as part of identity for EgoLife-family data.
        identity = {key: raw[key] for key in
                    ('video_id', 'question', 'candidates', 'answer', 'query_time', 'target_time')
                    if key in raw}
        records.append({'sample_idx': sample.sample_idx, 'video_id': sample.video_id,
                        'question_type': sample.question_type,
                        'question_identity_sha256': stable_hash(identity)})
        if not sample.video_path or not Path(sample.video_path).exists():
            missing.add(sample.video_id)
    metadata_hashes = []
    if b['name'] == 'normalized_development':
        paths = [Path(b['questions_path'])]
    elif b['name'] == 'videomme':
        paths = [Path(b['parquet_path'])]
    elif b['name'] == 'lvbench':
        paths = [Path(b['meta_path'])]
    elif b['name'] == 'longvideobench':
        paths = [Path(b['bench_root']) / 'lvb_val.json']
    else:
        from src.dataloader.egolife import _files_for, _person_from_path
        paths = [p for p in _files_for(b['name'], Path(b['bench_root']))
                 if not b.get('filter_people') or _person_from_path(p) in b['filter_people']]
    for path in paths:
        metadata_hashes.append({'name': path.name,
                                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    return {'schema_version': 1, 'benchmark': b['name'],
            'loaded_questions': len(records),
            'loaded_unique_videos_or_people': len({r['video_id'] for r in records}),
            'loaded_questions_manifest_sha256': stable_hash(records),
            'question_type_counts': dict(sorted(Counter(r['question_type'] for r in records).items())),
            'missing_loaded_video_ids': sorted(missing),
            'metadata_files': metadata_hashes, 'records': records,
            'scope': 'Current loader output; no proof of the historical paper subset.',
            'limitations': ['Some loaders skip unavailable/malformed items. Compare metadata and manifest '
                           'across methods; this does not enumerate every skipped source row.',
                           'Video existence is not a decode/integrity or full person-stream check.',
                           'No raw data, gold answers or videos are redistributed by this tool.']}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--expect-questions', type=int)
    ap.add_argument('--expect-videos', type=int)
    ap.add_argument('--compare', type=Path, help='Manifest expected to have identical loaded records')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if args.out.exists() and not args.force:
        ap.error('--out exists; use a fresh filename or --force')
    try:
        from src.config import load_config
        report = inspect(load_config(args.config))
        if report['missing_loaded_video_ids']:
            raise ValueError('Loaded sample video paths are missing')
        if args.expect_questions is not None and report['loaded_questions'] != args.expect_questions:
            raise ValueError('Loaded question count does not match --expect-questions')
        if args.expect_videos is not None and report['loaded_unique_videos_or_people'] != args.expect_videos:
            raise ValueError('Loaded video/person count does not match --expect-videos')
        if args.compare:
            other = json.loads(args.compare.read_text())
            if (other['benchmark'] != report['benchmark'] or
                other['loaded_questions_manifest_sha256'] != report['loaded_questions_manifest_sha256'] or
                other['metadata_files'] != report['metadata_files']):
                raise ValueError('Input manifest differs from --compare; do not compare as the same question set')
    except (ValueError, KeyError, OSError) as exc:
        # OSError strings can contain private paths. Do not echo them.
        ap.error(str(exc) if isinstance(exc, ValueError) else
                 'Input metadata/config unavailable or malformed; check paths and required fields')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(f"Loaded {report['loaded_questions']} questions / "
          f"{report['loaded_unique_videos_or_people']} videos or people. Manifest written.")


if __name__ == '__main__':
    main()
