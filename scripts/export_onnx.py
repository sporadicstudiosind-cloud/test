"""Export Iridium (text only, no KV cache, fixed n_loops) to ONNX for the browser.

Usage: python scripts/export_onnx.py CKPT OUT_DIR [--loops 1]
Writes OUT_DIR/iridium.onnx (input ids int64 [1,T] model-id space, output last-token logits [1,V])
and OUT_DIR/tokenizer.json (Hugging Face byte-level BPE).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

from iridium.cli import _load_chat_checkpoint
from iridium.codecs.bank import TensorBatch, continuous_dims
from iridium.codecs.spans import MODALITY_INDEX, collate
from iridium.runtime import chat
import iridium.model.layers as _layers
_layers._ENABLE_GQA_SUPPORTED = False


def _cumprod(g, x, dim, dtype=None):
    # cumprod has no ONNX op; inputs here are halting probabilities in [0, 1], so exp(cumsum(log x)) is exact up to fp error.
    axis = g.op("Constant", value_t=torch.tensor(dim if isinstance(dim, int) else dim.node()["value"], dtype=torch.long))
    return g.op("Exp", g.op("CumSum", g.op("Log", x), axis))


torch.onnx.register_custom_op_symbolic("aten::cumprod", lambda g, x, dim, dtype=None: _cumprod(g, x, torch.onnx.symbolic_helper._get_const(dim, "i", "dim")), 17)  # exporters cannot convert SDPA(enable_gqa=True)

TEXT, CONTROL = MODALITY_INDEX["text"], MODALITY_INDEX["control"]


class TextOnly(torch.nn.Module):
    def __init__(self, model, n_loops):
        super().__init__()
        self.model, self.n_loops = model, n_loops
        dims = continuous_dims(model.cfg.codecs)
        s = chat.conversation_sample([chat.Turn("user", "hi")])
        self.template = TensorBatch(collate([s], dims), device="cpu")

    def forward(self, ids):
        t = self.template
        b = object.__new__(TensorBatch)
        T = ids.shape[1]
        b.discrete = ids
        b.modality = torch.where(ids < chat.TEXT_OFFSET, CONTROL, TEXT)
        pos = torch.arange(T, dtype=torch.long).unsqueeze(0)
        b.positions = pos
        b.rope_positions = pos.unsqueeze(-1).expand(1, T, 3)
        b.valid = torch.ones_like(ids, dtype=torch.bool)
        b.supervised = torch.zeros_like(ids, dtype=torch.bool)
        b.span_id = torch.zeros_like(ids)
        b.scalars = torch.zeros(1, T, t.scalars.shape[-1])
        b.continuous = {k: torch.zeros(1, T, v.shape[-1]) for k, v in t.continuous.items()}
        b.grids = []
        b.meta = t.meta
        out = self.model(b, n_loops=self.n_loops)
        return self.model.codecs.text_head(out.hidden[:, -1:])[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("out")
    ap.add_argument("--loops", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model, manifest = _load_chat_checkpoint(Path(a.ckpt).resolve(), "cpu")
    (out / "tokenizer.json").write_text(manifest["tokenizer"]["state"]["json"], encoding="utf-8")
    wrap = TextOnly(model, a.loops).eval()
    probe = torch.tensor([[1, 7] + list(range(300, 360)) + [8]])
    with torch.no_grad():
        sparse = wrap(probe)
        model.bank.dense_export = True
        dense = wrap(probe)
    print("dense vs routed (torch) max abs diff", float((sparse - dense).abs().max()))
    ids = torch.tensor([[1, 7, 16 + 72, 16 + 105, 8]], dtype=torch.long)
    with torch.no_grad():
        ref = wrap(ids)
    path = out / "iridium.onnx"
    T = torch.export.Dim("T", min=2, max=model.cfg.max_seq_len)
    try:
        torch.onnx.export(wrap, (ids,), str(path), dynamo=True, input_names=["ids"],
                          output_names=["logits"], dynamic_shapes={"ids": {1: T}},
                          external_data=False)
        print("exported with dynamo")
    except Exception as e:
        import traceback; open("dynamo_err.txt","w",encoding="utf-8").write(traceback.format_exc()); print("dynamo failed", file=sys.stderr)
        torch.onnx.export(wrap, (ids,), str(path), dynamo=False, input_names=["ids"],
                          output_names=["logits"], dynamic_axes={"ids": {1: "T"}},
                          opset_version=17)
        print("exported with torchscript")
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for test in (ids, torch.tensor([[1, 7] + list(range(100, 160)) + [8]])):
        with torch.no_grad():
            r = wrap(test).numpy()
        o = sess.run(None, {"ids": test.numpy()})[0]
        print("T", test.shape[1], "max abs diff", float(np.abs(r - o).max()),
              "argmax match", int(r.argmax()) == int(o.argmax()))
    print("size MB", path.stat().st_size / 1e6)
    json.dump({"text_offset": chat.TEXT_OFFSET, "bos": chat.BOS, "user": chat.USER,
               "assistant": chat.ASSISTANT, "system": chat.SYSTEM,
               "stop_ids": list(chat.STOP_IDS), "max_seq_len": model.cfg.max_seq_len,
               "n_loops": a.loops}, open(out / "config.json", "w"))


if __name__ == "__main__":
    main()






