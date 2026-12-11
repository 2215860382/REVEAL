#!/usr/bin/env python3
"""Record the current host, not historical experiment infrastructure.

No model imports, network calls, environment-variable dumps, host/user names,
GPU UUIDs, full pip freeze, paths, or authentication values are collected.
Run separately on each inference/embedding server as well as the client.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess

PACKAGES = (
    'numpy', 'pandas', 'pyarrow', 'pillow', 'pyyaml', 'pydantic', 'requests',
    'aiohttp', 'opencv-python', 'torch', 'torchvision', 'transformers',
    'accelerate', 'qwen-vl-utils', 'decord', 'huggingface-hub', 'safetensors',
    'sentencepiece', 'protobuf', 'einops', 'av', 'FlagEmbedding',
    'sentence-transformers', 'fastapi', 'uvicorn', 'httpx', 'vllm',
)


def command(args):
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def hardware():
    cpu = None
    cores = None
    mem = None
    try:
        text = Path('/proc/cpuinfo').read_text()
        cpu = next((line.split(':', 1)[1].strip() for line in text.splitlines()
                    if line.startswith('model name')), None)
        cores = sum(line.startswith('processor\t') for line in text.splitlines())
    except OSError:
        pass
    try:
        mem = next(int(line.split()[1]) * 1024 for line in
                   Path('/proc/meminfo').read_text().splitlines()
                   if line.startswith('MemTotal:'))
    except (OSError, StopIteration, ValueError):
        pass
    gpu = command(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                   '--format=csv,noheader,nounits'])
    return {'cpu_model': cpu, 'logical_cpus_visible': cores, 'ram_bytes_host': mem,
            'gpu_name_memory_mib_driver_csv': gpu,
            'cuda_compiler_version': command(['nvcc', '--version']),
            'note': 'Host visibility, not per-job allocations; null means unavailable. '
                    'Driver/compiled CUDA versions do not prove runtime compatibility.'}


def collect(purpose):
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    try:
        distribution = platform.freedesktop_os_release().get('PRETTY_NAME')
    except OSError:
        distribution = None
    return {'schema_version': 1,
            'captured_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'purpose': purpose,
            'historical_environment_claimed': False,
            'python': platform.python_version(),
            'os': {'system': platform.system(), 'distribution': distribution,
                   'kernel': platform.release(), 'machine': platform.machine()},
            'hardware': hardware(), 'package_versions': packages,
            'ffmpeg_version_line': (command(['ffmpeg', '-version']) or '').split('\n')[0] or None,
            'model_weights_loaded': False,
            'limitations': ['Versions only: no import/ABI/GPU or end-to-end validation.',
                           'Does not set/record experiment seeds or infer run counts.',
                           'Review the report before redistribution.']}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--purpose', required=True, choices=['preparation', 'new-experiment'],
                    help='Required label; neither value proves a successful experiment')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--force', action='store_true', help='Explicitly replace an existing snapshot')
    args = ap.parse_args()
    if args.out.exists() and not args.force:
        ap.error('--out exists; use a fresh filename or --force')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(collect(args.purpose), ensure_ascii=False, indent=2) + '\n')
    print('Current-host environment snapshot written; no experiment was run.')


if __name__ == '__main__':
    main()
