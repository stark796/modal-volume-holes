"""Download from a Modal Volume without accepting cut-off blocks. Works with a stock `modal` install.

    python vget.py VOLUME REMOTE_PATH LOCAL_FILE            # strict download, prints the SHA-256
    python vget.py --probe VOLUME REMOTE_PATH --repeat 3    # measure: saves nothing, prints counts

The download doesn't ask for trimmed blocks, so every block has exactly one right length.

The probe fetches blocks both ways, trimmed and whole, and compares them. It never prints a URL or anything from the
file. Each round downloads up to twice the file's size; for a big file, `--blocks 100` takes 100 random blocks a round
(up to 1.7 GB). Cut blocks are a fraction of a percent, so finding one takes hundreds of fetches.

This uses Modal's internal RPCs. It's a stopgap, not an API.
"""

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import random
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import modal
from modal.client import _Client
from modal.volume import _Volume
from modal_proto import api_pb2

BLOCK = 8 * 1024 * 1024
ATTEMPTS = 6
NETWORK = (aiohttp.ClientError, asyncio.TimeoutError, OSError)


async def block_urls(client, volume, path: str, trimmed: bool):
    stub = getattr(client, "_stub", None) or client.stub
    req = api_pb2.VolumeGetFile2Request(volume_id=volume.object_id, path=path)
    if trimmed:
        req.client_pads_blocks = True
    resp = await stub.VolumeGetFile2(req)
    if resp.start != 0 or len(resp.get_urls) != -(-resp.len // BLOCK):
        raise SystemExit(f"unexpected block layout: start={resp.start} len={resp.len} urls={len(resp.get_urls)}")
    return list(resp.get_urls), resp.len


class Digest:
    """Checks a body against its Repr-Digest. `sha-256` covers all of it. `modal-sha-256-prefix`, which the server sends
    with whole blocks that end in zeros, covers the first `len` bytes and says the rest are zeros."""

    def __init__(self, header: str | None):
        self.kind, self.left = "unknown digest" if header else "no digest", None
        self.sha, self.zeros = hashlib.sha256(), True
        plain = re.findall(r"(?:^|,)\s*sha-256=:([A-Za-z0-9+/]{43}=):", header or "")
        prefix = re.findall(r"(?:^|,)\s*modal-sha-256-prefix=:([A-Za-z0-9+/]{43}=):\s*;\s*len=(\d+)", header or "")
        if plain:  # if a key repeats, the last one counts
            self.kind, self.want = "digest", base64.b64decode(plain[-1])
        elif prefix:
            self.kind, self.want, self.left = "prefix digest", base64.b64decode(prefix[-1][0]), int(prefix[-1][1])

    def update(self, chunk: bytes):
        if self.kind in ("digest", "prefix digest"):
            covered = len(chunk) if self.left is None else min(len(chunk), self.left)
            self.sha.update(chunk[:covered])
            if self.left is not None:
                self.left -= covered
                self.zeros &= chunk.count(0, covered) == len(chunk) - covered

    def result(self) -> str:
        if self.kind not in ("digest", "prefix digest"):
            return self.kind
        good = self.sha.digest() == self.want and self.zeros and not self.left
        return f"{'good' if good else 'BAD'} {self.kind}"


# ---- strict download -------------------------------------------------------------------------


async def fetch_whole(session, url: str, expected: int, stats: Counter) -> bytes:
    for attempt in range(ATTEMPTS):
        if attempt:
            await asyncio.sleep(0.1 * 2**attempt)
        try:
            async with session.get(url) as resp:
                resp.raise_for_status()
                body = await resp.read()
                digest = Digest(resp.headers.get("Repr-Digest"))
                digest.update(body)
        except NETWORK:
            stats["failed requests"] += 1
            continue
        if len(body) != expected:
            stats["wrong length"] += 1
        elif digest.result().startswith("BAD"):
            stats["bad digest"] += 1
        else:
            return body
    raise SystemExit(f"FAILED: a block never arrived intact in {ATTEMPTS} attempts {dict(stats)}")


async def download(session, urls, size, out: Path, concurrency: int, stats: Counter) -> str:
    fd, name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".part", dir=out.parent)
    part = Path(name)
    sem = asyncio.Semaphore(concurrency)
    try:
        with open(fd, "wb") as f:

            async def one(i: int, url: str):
                async with sem:
                    body = await fetch_whole(session, url, min(BLOCK, size - i * BLOCK), stats)
                    f.seek(i * BLOCK)  # no await between seek and write
                    f.write(body)

            async with asyncio.TaskGroup() as tg:
                for i, u in enumerate(urls):
                    tg.create_task(one(i, u))
            f.flush()
            os.fsync(f.fileno())
        with part.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        umask = os.umask(0)
        os.umask(umask)
        part.chmod(0o666 & ~umask)  # temporary files start out private
        os.replace(part, out)
        return digest
    finally:
        part.unlink(missing_ok=True)


# ---- probe -----------------------------------------------------------------------------------


async def look(session, url: str, expected: int):
    """Fetch a block and return (length, hash once padded with zeros, digest result), or the kind of failure."""
    sha, n = hashlib.sha256(), 0
    try:
        async with session.get(url) as resp:
            if resp.status != 200:
                return f"HTTP {resp.status}"
            digest = Digest(resp.headers.get("Repr-Digest"))
            async for chunk in resp.content.iter_any():
                sha.update(chunk)
                digest.update(chunk)
                n += len(chunk)
    except NETWORK as e:
        return type(e).__name__  # never the message: it can contain the signed URL
    sha.update(bytes(max(0, expected - n)))
    return n, sha.digest(), digest.result()


def classify(seen: list, expected: dict[int, int]) -> dict:
    """Judge every response against the whole copies of the same block."""
    whole: dict[int, Counter] = {}
    for way, i, got in seen:
        if way == "whole" and not isinstance(got, str) and got[0] == expected[i]:
            whole.setdefault(i, Counter())[got[1]] += 1
    truth = {i: c.most_common(1)[0][0] for i, c in whole.items()}

    counts = {"trimmed": Counter(), "whole": Counter()}
    for way, i, got in seen:
        if isinstance(got, str):
            counts[way][f"request failed: {got}"] += 1
            continue
        length, padded, digest = got
        if length > expected[i]:
            kind = "TOO LONG"
        elif i not in truth:
            kind = "never seen whole" if length < expected[i] else "complete"
        elif padded != truth[i]:
            kind = "CUT" if length < expected[i] else "WRONG BYTES"
        else:
            kind = "zeros left off" if length < expected[i] else "complete"
        counts[way][f"{kind}, {digest}"] += 1
    return {f"asked for {way}": dict(sorted(c.items())) for way, c in counts.items()}


async def probe(session, client, volume, path: str, concurrency: int, repeat: int, blocks: int | None = None) -> int:
    seen, expected, size, rounds, stopped = [], {}, None, 0, None
    sem = asyncio.Semaphore(concurrency)

    async def one(i: int, trimmed: str, whole: str):
        async with sem:
            seen.append(("trimmed", i, await look(session, trimmed, expected[i])))
            seen.append(("whole", i, await look(session, whole, expected[i])))
            print(f"\rround {rounds} of {repeat}: {len(seen)} responses so far", end="", file=sys.stderr, flush=True)

    try:
        for rounds in range(1, repeat + 1):
            # New URLs every round, so they can't expire on a long run.
            (trimmed, a), (whole, b) = [await block_urls(client, volume, path, t) for t in (True, False)]
            if size is None:
                size = a
                expected = {i: min(BLOCK, size - i * BLOCK) for i in range(len(trimmed))}
                blocks = min(blocks or len(trimmed), len(trimmed))
                print(f"downloading up to {2 * repeat * min(size, blocks * BLOCK) / 1e9:.1f} GB", file=sys.stderr)
            if not a == b == size:
                stopped = "the file changed size"
                break
            async with asyncio.TaskGroup() as tg:
                for i in random.sample(range(len(trimmed)), blocks):
                    tg.create_task(one(i, trimmed[i], whole[i]))
    except (Exception, asyncio.CancelledError) as e:
        if size is None:
            raise  # nothing fetched yet: a wrong name, or not logged in
        stopped = type(e).__name__
    print(file=sys.stderr)
    report = {
        "modal": modal.__version__,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "file": f"{size} bytes, {len(expected)} blocks",
        "volume version": (volume._metadata.version or 1) if volume._metadata else None,
        "rounds": rounds,
        **classify(seen, expected),
    }
    if stopped:
        report["stopped early"] = stopped
    print(json.dumps(report, indent=1))
    return 1 if stopped or all(isinstance(got, str) for _, _, got in seen) else 0


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("volume")
    ap.add_argument("remote_path")
    ap.add_argument("local_file", nargs="?", type=Path)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--blocks", type=int, help="probe this many random blocks a round instead of all of them")
    ap.add_argument("--concurrency", type=int, help="default: 32, or 128 for --probe, like `modal volume get`")
    args = ap.parse_args()
    if args.probe == bool(args.local_file):
        ap.error("give LOCAL_FILE, or --probe without one")
    if args.repeat < 1 or (args.blocks is not None and args.blocks < 1):
        ap.error("--repeat and --blocks must be at least 1")
    if args.local_file and not args.local_file.parent.is_dir():
        ap.error(f"{args.local_file.parent} is not a folder")
    if args.local_file and args.local_file.exists():
        ap.error(f"{args.local_file} already exists")
    if args.probe and "client_pads_blocks" not in api_pb2.VolumeGetFile2Request.DESCRIPTOR.fields_by_name:
        ap.error(f"--probe needs modal 1.6.0 or later; this is {modal.__version__}")

    client = await _Client.from_env()
    volume = _Volume.from_name(args.volume)
    await volume.hydrate(client)
    path = args.remote_path.lstrip("/")
    concurrency = args.concurrency or (128 if args.probe else 32)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=60)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=concurrency)) as session:
        if args.probe:
            return await probe(session, client, volume, path, concurrency, args.repeat, args.blocks)
        stats: Counter = Counter()
        urls, size = await block_urls(client, volume, path, trimmed=False)
        try:
            digest = await download(session, urls, size, args.local_file, concurrency, stats)
        except* SystemExit as group:
            raise SystemExit(str(group.exceptions[0])) from None
        print(f"{digest}  {args.local_file}")
        print(f"{size} bytes, retried: {dict(stats) or 'nothing'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except modal.exception.Error as e:  # a wrong name, a wrong path, not logged in
        sys.exit(f"{type(e).__name__}: {e}")
