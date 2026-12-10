"""Read qwen4-oracle-dump files (see dump.cpp for the format)."""
import struct
import sys

import numpy as np


def read(path):
    """Yield (step, tokens, records) with records a list of (name, array)."""
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"Q4OR", "not a qwen4-oracle dump"
    (version,) = struct.unpack_from("<I", data, 4)
    assert version == 1
    off = 8
    while off < len(data):
        assert data[off:off + 4] == b"STEP"
        step, n_tok = struct.unpack_from("<II", data, off + 4)
        off += 12
        tokens = list(struct.unpack_from(f"<{n_tok}i", data, off))
        off += 4 * n_tok
        (n_rec,) = struct.unpack_from("<I", data, off)
        off += 4
        records = []
        for _ in range(n_rec):
            (name_len,) = struct.unpack_from("<H", data, off)
            off += 2
            name = data[off:off + name_len].decode()
            off += name_len
            dtype = data[off]
            off += 4
            ne = struct.unpack_from("<4q", data, off)
            off += 32
            n = ne[0] * ne[1] * ne[2] * ne[3]
            arr = np.frombuffer(data, dtype=np.int32 if dtype == 1 else np.float32, count=n, offset=off)
            off += 4 * n
            records.append((name, arr.reshape(ne[::-1])))
        yield step, tokens, records


if __name__ == "__main__":
    step_filter = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for step, tokens, records in read(sys.argv[1]):
        if step != step_filter:
            continue
        print("step", step, "tokens", tokens)
        for name, arr in records:
            print(f"  {name:32s} {str(arr.shape):24s} {arr.size}")
