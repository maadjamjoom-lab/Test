#!/usr/bin/env python3
"""Edit a photo with FLUX.1 Kontext through Hugging Face Inference Providers.

A free alternative to the Gemini route of the banana skill. It uses the free
monthly Inference Providers allowance of a Hugging Face account, so a handful
of edits per month cost nothing; beyond that Hugging Face bills or refuses.

The image and prompt are sent to Hugging Face, which forwards them to fal.ai.

Token: read from HF_TOKEN. In a Claude Code cloud environment whose network
proxy injects the token for router.huggingface.co, set HF_TOKEN=proxy-injected.

Usage:
    python3 tools/hf_kontext_edit.py --image room.jpg --prompt-file prompt.txt \
        --out redesign.jpg
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROUTER = "https://router.huggingface.co/fal-ai"
DEFAULT_MODEL = "fal-ai/flux-kontext/dev"  # black-forest-labs/FLUX.1-Kontext-dev
QUERY = "?_subdomain=queue"


def _request(method: str, url: str, token: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        sys.exit(f"HTTP {exc.code} from {urllib.parse.urlsplit(url).path}: {detail}")


def _data_url(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    with open(path, "rb") as fh:
        return f"data:{mime};base64,{base64.b64encode(fh.read()).decode()}"


def _save_image(url: str, out: str) -> None:
    if url.startswith("data:"):
        payload = base64.b64decode(url.split(",", 1)[1])
    else:
        with urllib.request.urlopen(url, timeout=120) as resp:
            payload = resp.read()
    if os.path.exists(out):
        sys.exit(f"Refusing to overwrite existing file: {out}")
    with open(out, "wb") as fh:
        fh.write(payload)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", required=True, help="Photo to edit")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt", help="Edit instruction")
    group.add_argument("--prompt-file", help="File holding the edit instruction")
    ap.add_argument("--out", required=True, help="Output image path (not overwritten)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="fal model id")
    ap.add_argument("--guidance", type=float, default=2.5, help="Guidance scale")
    ap.add_argument("--steps", type=int, default=28, help="Inference steps")
    ap.add_argument("--seed", type=int, help="Seed for repeatable results")
    ap.add_argument("--timeout", type=int, default=600, help="Seconds to wait")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set HF_TOKEN (or HF_TOKEN=proxy-injected behind the cloud proxy).")
    prompt = args.prompt or open(args.prompt_file, encoding="utf-8").read().strip()

    body = {
        "prompt": prompt,
        "image_url": _data_url(args.image),
        "guidance_scale": args.guidance,
        "num_inference_steps": args.steps,
        "num_images": 1,
        "output_format": "jpeg",
        "sync_mode": True,
    }
    if args.seed is not None:
        body["seed"] = args.seed

    job = _request("POST", f"{ROUTER}/{args.model}{QUERY}", token, body)
    if "request_id" not in job:
        sys.exit(f"Unexpected response: {json.dumps(job)[:500]}")
    path = urllib.parse.urlsplit(job["response_url"]).path
    print(f"queued request {job['request_id']}", file=sys.stderr)

    deadline = time.time() + args.timeout
    status = job.get("status")
    while status != "COMPLETED":
        if time.time() > deadline:
            sys.exit(f"Timed out waiting; last status {status}")
        time.sleep(2)
        status = _request("GET", f"{ROUTER}{path}/status{QUERY}", token).get("status")

    result = _request("GET", f"{ROUTER}{path}{QUERY}", token)
    images = result.get("images") or []
    if not images:
        sys.exit(f"No image in result: {json.dumps(result)[:500]}")
    _save_image(images[0]["url"], args.out)
    print(json.dumps({"out": args.out, "seed": result.get("seed"),
                      "width": images[0].get("width"), "height": images[0].get("height")}))


if __name__ == "__main__":
    main()
