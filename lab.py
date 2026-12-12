"""Run real Modal clients against injected storage faults and classify what each one does.

    python lab.py                                   # the `modal` installed next to this python
    python lab.py --client 1.5.3=/path/venv/bin/python --client patched=/other/bin/python

Every client runs in its own subprocess, unmodified. The only question asked is:
if the bytes on disk are wrong, did the client say so?
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from fake_modal import SCENARIOS, FakeModal

SDK = """
import sys, modal
vol = modal.Volume.from_name("lab")
with open(sys.argv[2], "wb") as f:
    if sys.argv[1] == "read_file":
        for chunk in vol.read_file("f.bin"):
            f.write(chunk)
    else:
        vol.read_file_into_fileobj("f.bin", f)
"""

PATHS = {
    "cli get": lambda out: ["-m", "modal", "volume", "get", "lab", "f.bin", str(out)],
    "read_file": lambda out: ["-c", SDK, "read_file", str(out)],
    "into_fileobj": lambda out: ["-c", SDK, "into_fileobj", str(out)],
}


async def run(python: str, path: str, scenario: str, timeout: float) -> dict:
    async with FakeModal(scenario) as server:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.bin"
            env = {k: v for k, v in os.environ.items() if not k.startswith("MODAL_")}
            env |= {
                "MODAL_SERVER_URL": server.grpc,
                "MODAL_TOKEN_ID": "ak-lab",
                "MODAL_TOKEN_SECRET": "as-lab",
                "MODAL_CONFIG_PATH": str(Path(tmp) / "none.toml"),
            }
            proc = await asyncio.create_subprocess_exec(
                python,
                *PATHS[path](out),
                env=env,
                cwd=tmp,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                log, _ = await asyncio.wait_for(proc.communicate(), timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return {"outcome": "HANG"}
            got = out.read_bytes() if out.exists() else b""
        ok = hashlib.sha256(got).digest() == hashlib.sha256(server.data).digest()
        if proc.returncode == 0:
            outcome = "correct" if ok else "SILENT CORRUPTION"
        else:
            outcome = "error"
        return {
            "outcome": outcome,
            "exit": proc.returncode,
            "wrong_bytes": sum(a != b for a, b in zip(got, server.data)) if outcome.startswith("SILENT") else 0,
            "size_ok": len(got) == len(server.data),
            "requests": sum(server.hits.values()),
            "rpcs": server.rpcs,
            "body_bytes": server.body_bytes,
            "log_tail": log.decode(errors="replace").strip()[-300:],
        }


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--client", action="append", metavar="NAME=PYTHON", help="a client to test (repeatable)")
    ap.add_argument("--scenario", action="append", choices=list(SCENARIOS))
    ap.add_argument("--json", type=Path)
    ap.add_argument("--timeout", type=float, default=90)
    args = ap.parse_args()
    clients = dict(c.split("=", 1) for c in args.client or [f"installed={sys.executable}"])

    for name, python in clients.items():
        for path in PATHS:
            r = await run(python, path, "healthy-v1", args.timeout)
            if r["outcome"] != "correct":
                print(
                    f"{name} can't do a normal download ({path}), so there's nothing to compare:\n{r.get('log_tail')}"
                )
                return 2

    results, silent = [], 0
    for scenario in args.scenario or SCENARIOS:
        print(f"\n{scenario}: {SCENARIOS[scenario][2]}")
        for name, python in clients.items():
            cells = []
            for path in PATHS:
                r = await run(python, path, scenario, args.timeout)
                results.append({"client": name, "path": path, "scenario": scenario, **r})
                silent += r["outcome"] == "SILENT CORRUPTION"
                cells.append(f"{path}: {r['outcome']}")
            print(f"  {name:<14} " + "  |  ".join(cells), flush=True)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
    print(f"\n{silent} silent corruption(s) in {len(results)} runs")
    return 1 if silent else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
