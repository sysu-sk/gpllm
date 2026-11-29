"""Publish this folder to a GitHub repository through the REST API.

Why not `git push`? In this environment only api.github.com is reachable; the
git transport to github.com is blocked. The Git Data API builds the same commit
object graph server-side, so the result is an ordinary commit with a real tree.

Usage:
    set GITHUB_TOKEN=github_pat_...
    python tools/publish.py --repo <owner>/<name> [--branch main] [--dry-run]
"""
from __future__ import annotations
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

API = "https://api.github.com"
TEXT_EXT = {".py", ".md", ".txt", ".toml", ".cff", ".yml", ".yaml", ".json", ".gitignore"}


def call(method: str, path: str, token: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(f"{API}{path}", data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    if data:
        req.add_header("Content-Type", "application/json")
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read().decode()
            return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode()[:200]
            if e.code in (409, 422) and "empty" in detail:
                raise
            last = f"HTTP {e.code}: {detail}"
        except Exception as e:                       # network flake through the proxy
            last = repr(e)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{method} {path} failed: {last}")


def head_sha(repo: str, branch: str, token: str):
    try:
        return call("GET", f"/repos/{repo}/git/ref/heads/{branch}", token)["object"]["sha"]
    except Exception:
        return None


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout
    return [p for p in out.splitlines() if p.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="owner/name")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--message", default="GP-LLM: interpretable alpha factor mining")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN", "")
    if not token and not args.dry_run:
        sys.exit("GITHUB_TOKEN is not set")

    files = tracked_files()
    print(f"{len(files)} files tracked")

    entries, blobs = [], 0
    for path in files:
        raw = open(path, "rb").read()
        ext = os.path.splitext(path)[1].lower()
        if ext in TEXT_EXT or path in (".gitignore", "LICENSE"):
            entries.append({"path": path, "mode": "100644", "type": "blob",
                            "content": raw.decode("utf-8")})
        else:
            if args.dry_run:
                entries.append({"path": path, "mode": "100644", "type": "blob",
                                "content": "<binary>"})
                continue
            blob = call("POST", f"/repos/{args.repo}/git/blobs", token,
                        {"content": base64.b64encode(raw).decode(), "encoding": "base64"})
            entries.append({"path": path, "mode": "100644", "type": "blob", "sha": blob["sha"]})
            blobs += 1

    print(f"prepared {len(entries)} tree entries ({blobs} binary blobs)")
    if args.dry_run:
        print(json.dumps([e["path"] for e in entries], indent=1))
        return

    head = head_sha(args.repo, args.branch, token)
    if head is None:
        # the Git Data API refuses to write into a repository with zero commits,
        # so seed one file through the contents API first
        seed = base64.b64encode(b"# bootstrap\n").decode()
        call("PUT", f"/repos/{args.repo}/contents/.bootstrap", token,
             {"message": "chore: initialise repository", "content": seed, "branch": args.branch})
        head = head_sha(args.repo, args.branch, token)

    tree = call("POST", f"/repos/{args.repo}/git/trees", token, {"tree": entries})
    commit = call("POST", f"/repos/{args.repo}/git/commits", token,
                  {"message": args.message, "tree": tree["sha"], "parents": [head]})
    call("PATCH", f"/repos/{args.repo}/git/refs/heads/{args.branch}", token,
         {"sha": commit["sha"]})
    print(f"pushed commit {commit['sha'][:8]} to {args.repo}#{args.branch}")


if __name__ == "__main__":
    main()
