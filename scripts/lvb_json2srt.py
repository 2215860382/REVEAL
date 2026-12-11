#!/usr/bin/env python3
"""Strict Whisper-segments/seconds -> aligned SRT converter for new builds.

The historical helper was absent. This is a new explicit-format adapter, not
proof of the schema of any downloaded LongVideoBench release. Unknown layouts
are rejected, never interpreted as frame indices, milliseconds or shifted time.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path


def timestamp(seconds):
    if isinstance(seconds,bool) or not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds<0:
        raise ValueError('timestamps must be finite nonnegative seconds')
    ms=round(seconds*1000);h,rem=divmod(ms,3600000);m,rem=divmod(rem,60000);s,ms=divmod(rem,1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'


def convert(data):
    if not isinstance(data,dict) or not isinstance(data.get('segments'),list):
        raise ValueError('explicit Whisper schema requires an object with segments list')
    cues=[]
    for segment in data['segments']:
        if not isinstance(segment,dict) or not all(k in segment for k in ('start','end','text')):
            raise ValueError('every segment requires start/end/text')
        start,end=segment['start'],segment['end']
        a,b=timestamp(start),timestamp(end)
        if end<=start or a==b:raise ValueError('subtitle end must follow start at millisecond resolution')
        if not isinstance(segment['text'],str):raise ValueError('subtitle text must be a string')
        text=segment['text'].strip()
        if not text:continue
        if '\n\n' in text or '\r\r' in text:raise ValueError('blank lines within a cue require explicit cleanup')
        cues.append((start,end,text.replace('\r\n','\n')))
    if not cues:raise ValueError('no nonempty subtitle cues')
    cues.sort(key=lambda c:(c[0],c[1]))
    return '\n\n'.join(f'{i}\n{timestamp(a)} --> {timestamp(b)}\n{text}' for i,(a,b,text) in enumerate(cues,1))+'\n'


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--format',choices=['whisper-segments'],required=True)
    p.add_argument('--time-unit',choices=['seconds'],required=True)
    args=p.parse_args(argv);result=convert(json.loads(args.input.read_text()))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:f.write(result)
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,TypeError) as exc:raise SystemExit(str(exc))
