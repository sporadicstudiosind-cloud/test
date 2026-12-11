"""int8 dynamic quantisation of the exported graph + agreement check vs fp32."""
import json, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

d = Path(sys.argv[1])
src, dst = d / "iridium.onnx", d / "iridium.int8.onnx"
quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
a = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
b = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
rng = np.random.default_rng(0)
agree, diffs = 0, []
for i in range(20):
    ids = np.concatenate([[1, 7], rng.integers(16, 8000, size=int(rng.integers(5, 200))), [8]])[None].astype(np.int64)
    x, y = a.run(None, {"ids": ids})[0], b.run(None, {"ids": ids})[0]
    agree += int(x.argmax() == y.argmax()); diffs.append(float(np.abs(x - y).max()))
print(f"fp32 {src.stat().st_size/1e6:.0f} MB, int8 {dst.stat().st_size/1e6:.0f} MB; "
      f"top-1 agreement {agree}/20, max abs logit diff {max(diffs):.3f}")
cfg = json.loads((d / "config.json").read_text())
cfg["default_file"] = "iridium.int8.onnx"
(d / "config.json").write_text(json.dumps(cfg))
