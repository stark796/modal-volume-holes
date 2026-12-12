"""A fake Modal control plane + block store, with fault injection. No account or network needed.

It speaks just enough of Modal's public protocol (modal_proto, as shipped in the `modal`
wheel) for an unmodified released client to run `modal volume get`. Block bodies are served
the way the bug reports describe production: HTTP/1.1, chunked, no Content-Length.

The two kinds of Volume answer the way the real ones did on 11 December 2026:
  version 1 (the default)   blocks are always whole, and have no checksum
  version 2                 blocks have a checksum, and lose their trailing zeros if the client sets client_pads_blocks
"""

import base64
import hashlib
import random
from collections import Counter

import aiohttp.web
import grpclib.server
from grpclib.const import Handler, Cardinality
from grpclib import GRPCError, Status
from google.protobuf.empty_pb2 import Empty
from modal_proto import api_pb2

BLOCK = 8 * 1024 * 1024


def make_file(kind: str, seed: int = 7) -> bytes:
    rng = random.Random(seed)
    if kind == "dense":  # e.g. model weights: no block ends in zeros
        return b"".join(rng.randbytes(BLOCK - 1) + b"\x01" for _ in range(3)) + rng.randbytes(1_000_000) + b"\x01"
    if kind == "sparse":  # e.g. preallocated files: every block has a long zero tail
        return b"".join(rng.randbytes(1_000_000) + b"\x01" + bytes(BLOCK - 1_000_001) for _ in range(4))
    raise ValueError(kind)


# name -> (file kind, Volume version, description)
SCENARIOS = {
    "healthy-v1": ("dense", 1, "no fault"),
    "healthy-v1-zeros": ("sparse", 1, "no fault, blocks end in zeros"),
    "healthy-v2": ("dense", 2, "no fault"),
    "healthy-v2-zeros": ("sparse", 2, "no fault, blocks end in zeros, which get trimmed"),
    "cut-v1": ("dense", 1, "first response for block 1 ends early"),
    "cut-v1-final": ("dense", 1, "first response for the last block ends early"),
    "cut-v1-zeros": ("sparse", 1, "first response for block 1 ends early, in a block that ends in zeros"),
    "cut-v1-always": ("dense", 1, "every response for block 1 ends early"),
    "cut-v2": ("dense", 2, "first response for block 1 ends early"),
    "cut-v2-zeros": ("sparse", 2, "first response for block 1 ends early, in a trimmed block"),
    "http-error": ("dense", 1, "first response for block 1 is a 503"),
    "bitflip-v1": ("dense", 1, "one wrong byte, right length"),
    "bitflip-v2": ("dense", 2, "one wrong byte, right length"),
    "unmarked-trim": ("sparse", 1, "hypothetical: zeros left off with no checksum. I haven't seen a server do this"),
}


class FakeModal:
    def __init__(self, scenario: str):
        self.scenario = scenario
        kind, self.version, _ = SCENARIOS[scenario]
        self.data = make_file(kind)
        self.blocks = [self.data[i : i + BLOCK] for i in range(0, len(self.data), BLOCK)]
        self.hits: Counter[int] = Counter()
        self.rpcs = 0
        self.body_bytes = 0

    # ---- block store -------------------------------------------------------------------
    async def get_block(self, request: aiohttp.web.Request) -> aiohttp.web.StreamResponse:
        idx, mode = int(request.match_info["idx"]), request.match_info["mode"]
        block = self.blocks[idx]
        stored = block.rstrip(b"\0")
        trim = self.scenario == "unmarked-trim" or (self.version == 2 and mode == "trimmed")
        body = stored if trim else block
        headers = {}
        if self.version == 2:  # the real server uses a second form when it sends zeros that it doesn't store
            sha = base64.b64encode(hashlib.sha256(stored).digest()).decode()
            whole = body == stored
            headers["Repr-Digest"] = f"sha-256=:{sha}:" if whole else f"modal-sha-256-prefix=:{sha}:;len={len(stored)}"

        first = self.hits[idx] == 0
        self.hits[idx] += 1
        target = len(self.blocks) - 1 if self.scenario == "cut-v1-final" else 1
        if idx == target:
            if self.scenario == "http-error" and first:
                return aiohttp.web.Response(status=503)
            if self.scenario == "cut-v1-always" or (self.scenario.startswith("cut") and first):
                body = body[: len(stored) // 2]
            elif self.scenario.startswith("bitflip"):
                body = body[:500] + bytes([body[500] ^ 0xFF]) + body[501:]

        resp = aiohttp.web.StreamResponse(headers=headers)
        resp.enable_chunked_encoding()  # no Content-Length, as captured in modal-client#4131
        await resp.prepare(request)
        self.body_bytes += len(body)
        try:
            for i in range(0, len(body), 256 * 1024):
                await resp.write(body[i : i + 256 * 1024])
            await resp.write_eof()  # a *clean* end of body, even when cut
        except ConnectionResetError:
            pass  # the client gave up on the whole file
        return resp

    # ---- control plane -----------------------------------------------------------------
    async def _hello(self, stream):
        await stream.recv_message()
        await stream.send_message(api_pb2.ClientHelloResponse())

    async def _get_or_create(self, stream):
        await stream.recv_message()
        version = self.version
        metadata = api_pb2.VolumeMetadata(name="lab", version=version)
        await stream.send_message(
            api_pb2.VolumeGetOrCreateResponse(volume_id="vo-lab", version=version, metadata=metadata)
        )

    async def _list(self, stream):
        await stream.recv_message()
        entry = api_pb2.FileEntry(path="f.bin", type=api_pb2.FileEntry.FileType.FILE, size=len(self.data))
        await stream.send_message(api_pb2.VolumeListFiles2Response(entries=[entry]))

    async def _list_v1(self, stream):  # older clients ask for version 1 listings this way
        await stream.recv_message()
        entry = api_pb2.FileEntry(path="f.bin", type=api_pb2.FileEntry.FileType.FILE, size=len(self.data))
        await stream.send_message(api_pb2.VolumeListFilesResponse(entries=[entry]))

    async def _get_file(self, stream):
        req = await stream.recv_message()
        if req.path.lstrip("/") != "f.bin":
            raise GRPCError(Status.NOT_FOUND, "File not found")
        self.rpcs += 1
        mode = "trimmed" if getattr(req, "client_pads_blocks", False) else "full"
        urls = [f"{self.http}/block/{i}/{mode}" for i in range(len(self.blocks))]
        await stream.send_message(
            api_pb2.VolumeGetFile2Response(get_urls=urls, size=len(self.data), start=0, len=len(self.data))
        )

    def __mapping__(self):
        def unary(fn, req, resp, card=Cardinality.UNARY_UNARY):
            return Handler(fn, card, req, resp)

        p = "/modal.client.ModalClient/"
        return {
            p + "ClientHello": unary(self._hello, Empty, api_pb2.ClientHelloResponse),
            p + "VolumeGetOrCreate": unary(
                self._get_or_create, api_pb2.VolumeGetOrCreateRequest, api_pb2.VolumeGetOrCreateResponse
            ),
            p + "VolumeListFiles2": unary(
                self._list, api_pb2.VolumeListFiles2Request, api_pb2.VolumeListFiles2Response, Cardinality.UNARY_STREAM
            ),
            p + "VolumeListFiles": unary(
                self._list_v1, api_pb2.VolumeListFilesRequest, api_pb2.VolumeListFilesResponse, Cardinality.UNARY_STREAM
            ),
            p + "VolumeGetFile2": unary(self._get_file, api_pb2.VolumeGetFile2Request, api_pb2.VolumeGetFile2Response),
        }

    async def __aenter__(self):
        app = aiohttp.web.Application()
        app.add_routes([aiohttp.web.get("/block/{idx}/{mode}", self.get_block)])
        self._runner = aiohttp.web.AppRunner(app)
        await self._runner.setup()
        site = aiohttp.web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.http = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        self._grpc = grpclib.server.Server([self])
        await self._grpc.start("127.0.0.1", 0)
        self.grpc = f"http://127.0.0.1:{self._grpc._server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *_):
        self._grpc.close()
        await self._grpc.wait_closed()
        await self._runner.cleanup()
