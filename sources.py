"""Pinned inputs for ONNX image and sentence classification. No remote code."""
import hashlib
import json
from pathlib import Path
from time import perf_counter, sleep
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort

SEED = 6426
WORK = Path("work")
OUT = Path("out")
CPU = "CPUExecutionProvider"
MNIST = "https://huggingface.co/onnxmodelzoo/mnist-12/resolve/1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5/"
SST = ("https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english"
       "/resolve/714eb0fa89d2f80546fda750413ed43d93601a13/")
GLUE = "https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/"
FILES = {
    "image.onnx": (MNIST + "mnist-12.onnx",
                   "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"),
    "mnist.npz": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
                  "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"),
    "text.onnx": (SST + "onnx/model.onnx",
                  "252cf7048af94a1599019fef35961b2bd3d6db13df0b0a4b032b92baeae31939"),
    "vocab.txt": (SST + "vocab.txt", "fb140275c155a9c7c5a3b3e0e77a9e839594a938"),
    "config.json": (SST + "config.json", "b57fe5dfcb8ec3f9bab35ed427c3434e3c7dd1ba"),
    "sst2.parquet": (GLUE + "sst2/validation-00000-of-00001.parquet",
                     "a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(path, expected):
    if not path.is_file():
        return False
    if len(expected) == 64:
        return digest(path) == expected
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == expected


def fetch(name):
    url, identity = FILES[name]
    dest = WORK / name
    if verified(dest, identity):
        return dest
    tmp = dest.with_suffix(".download")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as stream, tmp.open("wb") as f:
                while block := stream.read(1 << 20):
                    f.write(block)
                    if f.tell() > 300_000_000:
                        raise ValueError("size limit")
            if not verified(tmp, identity):
                raise ValueError("unexpected content digest for " + name)
            tmp.replace(dest)
            return dest
        except (OSError, ValueError) as exc:
            print("FETCH", name, type(exc).__name__, getattr(exc, "code", ""), flush=True)
            if attempt == 2:
                raise RuntimeError(f"could not verify {name}") from None
            sleep(2 ** attempt)


def read_rows(kind):
    """Yield (split origin, row index, feature tensors, integer truth) in source order."""
    if kind == "image":
        with np.load(WORK / "mnist.npz", allow_pickle=False) as ds:
            for split in ("train", "test"):
                x, y = ds["x_" + split], ds["y_" + split]
                rows = range(len(y)) if split == "test" else range(512)
                for i in rows:
                    yield split, i, (x[i].astype("float32").reshape(1, 1, 28, 28) / 255.,), int(y[i])
    else:
        import pyarrow.parquet as pq
        from tokenizers import BertWordPieceTokenizer

        labels = json.loads((WORK / "config.json").read_text())["id2label"]
        assert labels == {"0": "NEGATIVE", "1": "POSITIVE"}
        tokenizer = BertWordPieceTokenizer(str(WORK / "vocab.txt"), lowercase=True)
        table = pq.read_table(WORK / "sst2.parquet", columns=["sentence", "label"])
        for i, row in enumerate(table.to_pylist()):
            ids = tokenizer.encode(row["sentence"]).ids
            assert ids[0] == 101 and ids[-1] == 102 and row["label"] in (0, 1)
            size = next(n for n in (16, 32, 64, 128, 256, 512) if n >= len(ids))
            values = np.zeros((1, size), dtype=np.int64)
            values[0, :len(ids)] = ids
            yield "validation", i, (values, (values != 0).astype(np.int64)), int(row["label"])


def rows(kind):
    rng = np.random.default_rng(SEED)
    seen, groups, parts = set(), {}, {"cal": [], "search": [], "holdout": []}
    for origin, idx, x, y in read_rows(kind):
        key = hashlib.sha256(b"".join(a.tobytes() for a in x)).digest()
        if key in seen:
            continue
        if origin == "train":
            if len(parts["cal"]) < 128:
                seen.add(key)
                parts["cal"].append((idx, x, y))
            continue
        seen.add(key)
        groups.setdefault((x[0].shape[-1], y), []).append((idx, x, y))
    for i, key in enumerate(sorted(groups)):
        group = groups[key]
        rng.shuffle(group)
        for j, row in enumerate(group):
            parts["search" if (j + i) % 2 == 0 else "holdout"].append(row)
    for samples in parts.values():
        rng.shuffle(samples)
    return parts


def fingerprint(samples):
    h = hashlib.sha256()
    for idx, x, label in samples:
        h.update(f"{idx}.{label}.".encode())
        for a in x:
            h.update(a.tobytes())
    return h.hexdigest()


def feed(kind, session, tensors):
    names = [v.name for v in session.get_inputs()]
    if kind == "image":
        assert len(names) == 1
        return {names[0]: tensors[0]}
    assert set(names) == {"input_ids", "attention_mask"}
    return dict(input_ids=tensors[0], attention_mask=tensors[1])


def prepare():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    manifest = {"seed": SEED, "files": {}, "splits": {}}
    for name in FILES:
        path = fetch(name)
        manifest["files"][name] = dict(sha256=digest(path), bytes=path.stat().st_size)
        print("VERIFIED", name, manifest["files"][name], flush=True)
    for kind in ("image", "text"):
        start = perf_counter()
        parts = rows(kind)
        elapsed = perf_counter() - start
        manifest["splits"][kind] = {
            part: {"count": len(xs), "sha256": fingerprint(xs),
                   "widths": sorted(set(x[0].shape[-1] for _, x, _ in xs))}
            for part, xs in parts.items()
        }
        print("SPLIT", kind, manifest["splits"][kind], flush=True)
        manifest["splits"][kind]["preparation_s"] = round(elapsed, 6)
        sess = ort.InferenceSession(str(WORK / (kind + ".onnx")), providers=[CPU])
        samples = parts["search"][:128]
        outputs = [sess.run(None, feed(kind, sess, x))[0] for _, x, y in samples]
        assert all(np.isfinite(x).all() for x in outputs)
        correct = sum(int(np.argmax(p)) == row[2] for p, row in zip(outputs, samples))
        print("PILOT", kind, correct, len(samples), sess.get_providers(),
              [v.name for v in sess.get_inputs()], outputs[0].shape, flush=True)
        assert correct >= .75 * len(samples), "verify feature preprocessing"
        del sess
    (OUT / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")


if __name__ == "__main__":
    prepare()
