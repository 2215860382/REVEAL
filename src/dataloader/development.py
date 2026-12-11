"""Explicit normalized development-corpus adapter (paper Sec. 3.2 / App. B.4).

This is NOT a claim about the official VideoMarathon raw schema or historical
split. Normalize authorized source data with an explicit field map first.
Only development configs are accepted; test benchmark examples are unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json


@dataclass
class DevelopmentSample:
    sample_idx: int
    video_id: str
    question_id: str
    question_type: str
    question: str
    candidates: list[str]
    answer: str
    video_path: str


def validate_record(row: dict) -> dict:
    if not isinstance(row, dict):
        raise ValueError('development record must be an object')
    out = dict(row)
    for name in ('video_id', 'question_id', 'question_type', 'question'):
        if not isinstance(out.get(name), str) or not out[name].strip():
            raise ValueError(f'missing/non-string {name}')
    if Path(out['video_id']).name != out['video_id'] or out['video_id'] in ('.', '..') or '\\' in out['video_id']:
        raise ValueError('video_id cannot contain path components')
    for name in ('sample_idx', 'answer_index'):
        if isinstance(out.get(name), bool) or not isinstance(out.get(name), int):
            raise ValueError(f'{name} must be an integer')
    if out['sample_idx'] < 0:
        raise ValueError('sample_idx must be nonnegative')
    opts = out.get('candidates')
    if (not isinstance(opts, list) or len(opts) < 2 or
            any(not isinstance(x, str) or not x.strip() for x in opts) or len(set(opts)) != len(opts)):
        raise ValueError('candidates must be distinct nonempty strings, at least two')
    if not 0 <= out['answer_index'] < len(opts):
        raise ValueError('answer_index outside candidates')
    if not isinstance(out.get('video_path'), str) or not out['video_path']:
        raise ValueError('video_path must explicitly identify the authorized input video')
    return out


def load_development(benchmark: dict) -> list[DevelopmentSample]:
    if benchmark.get('role') != 'development' or not benchmark.get('source_dataset'):
        raise ValueError('normalized_development requires role=development and source_dataset')
    path = Path(benchmark['questions_path'])
    video_root = Path(benchmark.get('video_dir', '.'))
    samples, ids, indices, paths = [], set(), set(), {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = validate_record(json.loads(line))
        if row['sample_idx'] in indices or row['question_id'] in ids:
            raise ValueError('duplicate sample_idx or question_id in development input')
        indices.add(row['sample_idx']); ids.add(row['question_id'])
        video = Path(row['video_path'])
        if not video.is_absolute():
            video = video_root / video
        if row['video_id'] in paths and paths[row['video_id']] != str(video):
            raise ValueError('one video_id maps to conflicting authorized video paths')
        paths[row['video_id']] = str(video)
        samples.append(DevelopmentSample(row['sample_idx'], row['video_id'], row['question_id'],
            row['question_type'], row['question'], list(row['candidates']),
            row['candidates'][row['answer_index']], str(video)))
    if not samples:
        raise ValueError('empty normalized development input')
    return samples
