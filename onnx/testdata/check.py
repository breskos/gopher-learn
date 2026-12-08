"""Checks the ONNX exports of gopher-learn with the ONNX checker and ONNX Runtime.

Usage: ONNX_FIXTURES=dir go test -run TestFixtures ./onnx && python check.py dir

For every <name>.onnx in dir, <name>.json holds the inputs, the outputs of the
Go model and the expected labels. The script fails if the model is not valid
ONNX or if ONNX Runtime computes other results.
"""

import glob
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort


def main(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.onnx")))
    if not files:
        sys.exit("no models found")
    failed = False
    for path in files:
        name = os.path.basename(path)[: -len(".onnx")]
        with open(path[: -len(".onnx")] + ".json") as f:
            fx = json.load(f)
        onnx.checker.check_model(onnx.load(path), full_check=True)
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        x = np.asarray(fx["input"], dtype=np.float32)
        names = [o.name for o in session.get_outputs()]
        results = dict(zip(names, session.run(None, {"input": x})))
        got = results[fx["output"]]
        want = np.asarray(fx["want"], dtype=np.float64)
        diff = np.max(np.abs(got - want) / np.maximum(1, np.abs(want)))
        ok = diff <= 1e-4
        if fx.get("labels"):
            labels = results["label"]
            for r, (l, w) in enumerate(zip(labels, fx["labels"])):
                if l != w and abs(want[r][l] - want[r][w]) > 1e-5:
                    print(f"{name}: row {r}: label {l}, want {w}")
                    ok = False
        print(f"{name}: {'ok' if ok else 'FAILED'} (largest relative difference {diff:.2g})")
        failed |= not ok
    if failed:
        sys.exit(1)
    print(f"{len(files)} models agree with ONNX Runtime {ort.__version__}")


if __name__ == "__main__":
    main(sys.argv[1])
