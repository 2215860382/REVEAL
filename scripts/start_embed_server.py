#!/usr/bin/env python3
"""Optional BGE-M3/SigLIP HTTP service matching REVEAL's existing clients.

Models load only when explicitly starting this command, never for --help or
when importing create_app. Image paths require a shared filesystem and must
resolve inside an explicitly allowed image root. Default binding is loopback.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def create_app(bge, siglip=None, image_roots=()):
    """Build routes around injected encoders (also usable with model-free fakes)."""
    from fastapi import FastAPI, HTTPException
    import numpy as np

    app = FastAPI(title="REVEAL embedding service")
    lock = threading.Lock()
    allowed = tuple(Path(p).resolve() for p in image_roots)

    def strings(body, field):
        value = body.get(field)
        if not isinstance(value, list) or not all(isinstance(s, str) for s in value):
            raise HTTPException(422, f"{field} must be a list of strings")
        return value

    def require_siglip():
        if siglip is None:
            raise HTTPException(503, "SigLIP is not configured")

    def vectors(fn, values):
        # The clients allow an empty request. Avoid the local SigLIP empty concat.
        if not values:
            return {"vectors": []}
        with lock:
            data = np.asarray(fn(values), dtype=np.float32)
        if data.ndim != 2 or len(data) != len(values) or not np.isfinite(data).all():
            raise HTTPException(500, "Invalid embedding backend output")
        return {"vectors": data.tolist()}

    @app.get("/health")
    def health():
        return {"status": "ok", "bge": True, "siglip": siglip is not None}

    @app.post("/bge/encode")
    def bge_encode(body: dict):
        return vectors(bge.encode, strings(body, "texts"))

    @app.post("/siglip/encode_text")
    def siglip_text(body: dict):
        require_siglip()
        return vectors(siglip.encode_text, strings(body, "texts"))

    @app.post("/siglip/encode_images")
    def siglip_images(body: dict):
        require_siglip()
        paths = strings(body, "paths")
        resolved = []
        for name in paths:
            path = Path(name).resolve()
            if not any(path.is_relative_to(root) for root in allowed):
                raise HTTPException(403, "Image is outside allowed roots")
            if not path.is_file():
                raise HTTPException(404, "Image not found")
            resolved.append(str(path))
        return vectors(siglip.encode_images, resolved)

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bge-model", required=True, help="Local BGE-M3 checkpoint path or approved model id")
    ap.add_argument("--siglip-model", help="Optional local SigLIP checkpoint path or approved model id")
    ap.add_argument("--bge-device", default="cuda:0")
    ap.add_argument("--siglip-device", default="cuda:0")
    ap.add_argument("--bge-fp32", action="store_true", help="Disable BGE float16 (e.g. for a CPU backend)")
    ap.add_argument("--image-root", action="append", default=[],
                    help="Allowed image directory (repeatable); required for image requests")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--allow-remote", action="store_true",
                    help="Explicitly allow non-loopback binding; service has no built-in auth")
    args = ap.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not args.allow_remote:
        ap.error("non-loopback binding requires --allow-remote and appropriate network access controls")
    from src.clients.embedder import BGEM3Embedder
    from src.clients.siglip_embedder import SigLIPEmbedder
    import uvicorn

    bge = BGEM3Embedder(args.bge_model, use_fp16=not args.bge_fp32, device=args.bge_device)
    siglip = SigLIPEmbedder(args.siglip_model, device=args.siglip_device) if args.siglip_model else None
    app = create_app(bge, siglip, args.image_root)
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
