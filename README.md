# holes

`modal volume get` sometimes writes a file with a few megabytes of zeros in the middle, prints
`✓ Finished downloading files to local!`, and exits 0
([#4157](https://github.com/modal-labs/modal-client/issues/4157), open on 1.7.0).

A download arrives in 8 MiB blocks, and sometimes one gets cut short. The client can only tell if the block came with a
checksum. So I checked which ones do, on Modal's real servers:

| Volume | blocks fetched | with a checksum |
|---|---|---|
| version 1, [the default](https://modal.com/docs/guide/volumes) | 437 | **0** |
| version 2 | 396 | **396** |

**So on version 1, a cut download looks exactly like a good one.**

That's the same few files fetched many times: 7 files on four version 1 Volumes, and 9 on five version 2 Volumes, some
uploaded from my laptop and some written in a container.

## See it happen

This runs the real, unmodified client against a fake Modal that ends one response early. You don't need an account.

```bash
pip install modal==1.7.0
python lab.py --scenario cut-v1 --scenario cut-v2
```

```
cut-v1: first response for block 1 ends early
  installed      cli get: SILENT CORRUPTION  |  read_file: SILENT CORRUPTION  |  into_fileobj: SILENT CORRUPTION

cut-v2: first response for block 1 ends early
  installed      cli get: correct  |  read_file: correct  |  into_fileobj: correct
```

Leave out `--scenario` for all fourteen. `--client name=/path/to/python` compares versions of the client.

## Why

To save bandwidth, the client tells the server it can leave the zeros off the end of a block, and puts them back itself.
So a short block was either trimmed or cut off, and the checksum (`Repr-Digest`) tells them apart. With no checksum, the
client assumes it was trimmed and fills the rest with zeros.

But version 1 didn't trim for me. I gave it files full of zeros, one with a whole block of them, and every byte came
back, whether or not the client allowed trimming. If that always holds, a short block on version 1 is always a cut one.

Blocks get cut on version 2 as well, and [#4131](https://github.com/modal-labs/modal-client/issues/4131) was one of
those. It went unnoticed because clients before 1.6.0 didn't check anything. Newer ones catch it there, thanks to the
checksum.

[`fix.patch`](fix.patch) closes the gap on version 1, in about 10 lines of `volume.py`: a short block with no checksum
gets retried, then fails.

| one block cut short | 1.7.0 | patched |
|---|---|---|
| version 1, once | silent corruption | correct |
| version 1, every time | silent corruption | error |
| version 2, once | correct | correct |

Version 2 still gets to skip its zeros. The patch applies to `modal-client` at `f0f3a85c`. Their volume, CLI and blob
tests pass, plus four new ones that fail without it.

- If some server does trim without sending a checksum, the patch rejects good files (`--scenario unmarked-trim`). I
  haven't seen one, but Modal should check.
- A failed download still leaves the bad file on disk, as it does today.
- A changed byte with the length intact still gets through on version 1. Only a checksum can catch that.

## If you use Volumes

For new ones, `modal volume create --version=2` and a client from 1.6.0 on. For files on version 1, compare a SHA-256
with one computed in a container, or download with this, which refuses short blocks:

```bash
python vget.py VOLUME PATH FILE
```

To see what your own Volume sends:

```bash
python vget.py --probe VOLUME PATH                 # downloads the file twice and prints counts
python vget.py --probe VOLUME PATH --blocks 100    # for big files: 100 random blocks, up to 1.7 GB
```

It never prints a URL or anything from the file. `test_vget.py` checks both commands against every scenario.

## What I don't know

I never caught a real cut block. At the rate @aimanmalib measured in #4157, 6 in 2,168, I had about a one in three
chance of seeing none in my 437. That rate is worse than it sounds: 8 of their 15 downloads of a 2.3 GB file were wrong.

I also don't know that their Volume is version 1. None of its blocks had a checksum, which fits. My numbers are from one
account on one day, 11 December 2026, and leave out requests that failed with a 503.

@jasondavies found the cut blocks in #4131. @aimanmalib found
the missing checksums, and suggested both rejecting short blocks without one and sending one with every block.
@aaliubimov has a [larger patch](https://github.com/aaliubimov/modal-client/commit/d5b6d45).

## Would you notice?

If the file is a model, maybe not. I zeroed the back half of each of OPT-125m's 30 blocks, one at a time, and measured
how much worse it got at predicting the healthy model's text ([`damage/`](damage)):

```
block  9  █████████████████████████████████████████████████████████  +7.12   output is all <s>
block  0  ████████████████                                          +2.06
block 10  ██████                                                    +0.70
          the other 27 cost between +0.02 and +0.38 nats per token
```

Block 9 dies because that hole covers the final layer norm, 3 KB that everything passes through. In a bigger
model that's a much smaller target. The other 29 still produce text, and seven of them answer my test prompt word for word
like the healthy model.

Nothing in the file format will tell you, either. Safetensors has no checksum. A `.pt` file has one for every tensor,
and `torch.load` doesn't check it (`damage/formats.py`).

## License

MIT, except `fix.patch`, which changes Modal's Apache-2.0 `modal-client` and is under the same terms as it.
