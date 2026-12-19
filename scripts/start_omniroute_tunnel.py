"""Run a cloudflared quick tunnel in front of OmniRoute and keep .env.production in sync.

Usage:
    python scripts/start_omniroute_tunnel.py
    python scripts/start_omniroute_tunnel.py --port 20128 --env .env.production

The tunnel URL changes on every run. This script prints it and rewrites LLM_BASE_URL
in the env file so `docker compose up` picks it up. Vercel env vars must be updated
separately (Vercel dashboard or CLI) because there is no local credential for that.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

CLOUDFLARED = Path.home() / ".omniroute" / "cloudflared" / "bin" / "cloudflared.exe"
if not CLOUDFLARED.is_file():
    # Fall back to PATH.
    CLOUDFLARED = Path("cloudflared")

URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)


def find_cloudflared() -> Path:
    if CLOUDFLARED.is_file():
        return CLOUDFLARED
    # Search common locations.
    for candidate in [
        Path("/usr/local/bin/cloudflared"),
        Path("/usr/bin/cloudflared"),
        Path("C:/cloudflared/cloudflared.exe"),
    ]:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("cloudflared binary not found. Install it first.")


def update_env(env_path: Path, url: str) -> None:
    if not env_path.is_file():
        print(f"WARNING: {env_path} not found; skipping update.")
        return
    lines = env_path.read_text().splitlines()
    out = []
    found = False
    for line in lines:
        if line.startswith("LLM_BASE_URL="):
            out.append(f"LLM_BASE_URL={url}/v1")
            found = True
        else:
            out.append(line)
    if not found:
        out.append(f"LLM_BASE_URL={url}/v1")
    env_path.write_text("\n".join(out) + "\n")
    print(f"Updated {env_path}: LLM_BASE_URL={url}/v1")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=20128)
    parser.add_argument("--env", default=".env.production")
    args = parser.parse_args()

    cf = find_cloudflared()
    env_path = Path(args.env)
    print(f"Starting quick tunnel to http://127.0.0.1:{args.port} using {cf}")

    proc = subprocess.Popen(
        [str(cf), "tunnel", "--url", f"http://127.0.0.1:{args.port}", "--http-host-header", "localhost"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    url_found = None
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            print(line, flush=True)
            if url_found is None:
                m = URL_RE.search(line)
                if m:
                    url_found = m.group(0)
                    print(f"\n>>> Tunnel URL: {url_found}\n", flush=True)
                    update_env(env_path, url_found)
                    print("Restart `docker compose up` to use the new URL.", flush=True)
                    print("For Vercel, set LLM_BASE_URL in the dashboard to the URL above + /v1.", flush=True)
        return proc.wait()
    except KeyboardInterrupt:
        print("\nStopping tunnel...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0


if __name__ == "__main__":
    sys.exit(main())
