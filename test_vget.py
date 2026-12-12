"""vget.py against every scenario, on the modal install given as argv[1] (default: this python).

Prints one line per check and exits 1 if any of them is wrong.
"""

import asyncio
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from fake_modal import SCENARIOS, FakeModal

VGET = str(Path(__file__).with_name("vget.py"))
REPEAT = 2

# scenario -> (download works?, what the probe must count when asking for trimmed blocks, and for whole ones)
EXPECTED = {
    "healthy-v1": (True, *[{"complete, no digest": 8}] * 2),
    "healthy-v1-zeros": (True, *[{"complete, no digest": 8}] * 2),
    "healthy-v2": (True, *[{"complete, good digest": 8}] * 2),
    "healthy-v2-zeros": (True, {"zeros left off, good digest": 8}, {"complete, good prefix digest": 8}),
    "cut-v1": (True, {"complete, no digest": 7, "CUT, no digest": 1}, {"complete, no digest": 8}),
    "cut-v1-final": (True, {"complete, no digest": 7, "CUT, no digest": 1}, {"complete, no digest": 8}),
    "cut-v1-zeros": (True, {"complete, no digest": 7, "CUT, no digest": 1}, {"complete, no digest": 8}),
    "cut-v1-always": (False, *[{"complete, no digest": 6, "never seen whole, no digest": 2}] * 2),
    "cut-v2": (True, {"complete, good digest": 7, "CUT, BAD digest": 1}, {"complete, good digest": 8}),
    "cut-v2-zeros": (
        True,
        {"zeros left off, good digest": 7, "CUT, BAD digest": 1},
        {"complete, good prefix digest": 8},
    ),
    "http-error": (True, {"complete, no digest": 7, "request failed: HTTP 503": 1}, {"complete, no digest": 8}),
    "bitflip-v1": (None, *[{"complete, no digest": 8}] * 2),  # no client can see this one
    "bitflip-v2": (False, *[{"complete, good digest": 6, "complete, BAD digest": 2}] * 2),
    "unmarked-trim": (False, *[{"never seen whole, no digest": 8}] * 2),
}


async def run(python, server, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MODAL_")} | {
        "MODAL_SERVER_URL": server.grpc,
        "MODAL_TOKEN_ID": "ak-lab",
        "MODAL_TOKEN_SECRET": "as-lab",
        "MODAL_CONFIG_PATH": os.devnull,
    }
    pipe = asyncio.subprocess.PIPE
    p = await asyncio.create_subprocess_exec(python, VGET, *args, env=env, stdout=pipe, stderr=pipe)
    out, err = await p.communicate()
    return p.returncode, out.decode(), err.decode()


async def main() -> int:
    python, bad = (sys.argv[1:] or [sys.executable])[0], 0

    def check(scenario, what, good, detail):
        nonlocal bad
        bad += not good
        print(
            f"{'ok  ' if good else 'FAIL'} {scenario:<23} {what:<9} {detail if not good else ''}".rstrip(), flush=True
        )

    assert EXPECTED.keys() == SCENARIOS.keys()
    for scenario, (works, trimmed, whole) in EXPECTED.items():
        async with FakeModal(scenario) as server:
            with tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / "f.bin"
                code, out, err = await run(python, server, "lab", "f.bin", str(file))
                sha = hashlib.sha256(server.data).hexdigest()
                if works:
                    good = code == 0 and out.startswith(sha) and hashlib.sha256(file.read_bytes()).hexdigest() == sha
                elif works is None:
                    good = code == 0
                else:
                    good = code != 0 and "never arrived intact" in err and not os.listdir(tmp)
                check(scenario, "download", good, f"exit={code} {err[-300:]}")

            server.hits.clear()
            code, out, err = await run(python, server, "--probe", "lab", "f.bin", "--repeat", str(REPEAT))
            try:
                got = json.loads(out)
                good = got["asked for trimmed"] == trimmed and got["asked for whole"] == whole and code == 0
            except ValueError:
                good = False
            check(scenario, "probe", good and "http" not in out + err, f"exit={code} {out} {err[-300:]}")

    print(f"\n{bad} failed" if bad else "\nall passed")
    return 1 if bad else 0


sys.exit(asyncio.run(main()))
