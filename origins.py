"""Inspect upstream file metadata for a source lock. Never fetch executable code."""
import json
import re
from urllib.request import urlopen

SOURCES = {
    "models/onnxmodelzoo/mnist-12": ["mnist-12.onnx"],
    "models/distilbert/distilbert-base-uncased-finetuned-sst-2-english":
        ["onnx/model.onnx", "vocab.txt", "config.json"],
    "datasets/nyu-mll/glue": ["sst2/validation-00000-of-00001.parquet"],
}

if __name__ == "__main__":
    for name, paths in SOURCES.items():
        with urlopen(f"https://huggingface.co/api/{name}?blobs=true", timeout=30) as r:
            info = json.load(r)
        assert re.fullmatch("[0-9a-f]{40}", info["sha"])
        print("ORIGIN", name, info["sha"], info.get("cardData", {}).get("license"), flush=True)
        for item in info["siblings"]:
            path = item["rfilename"]
            if path in paths:
                print("FILE", path, item.get("size"), item.get("blobId"),
                      item.get("lfs", {}).get("sha256"), flush=True)
