"""Export the trained eye-state model to ONNX and verify against PyTorch.

Usage: python -I scripts/eyestate/export.py <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from eyegeom import to_input  # noqa: E402
from train import build_model, load_images  # noqa: E402

OUT = Path(sys.argv[1]).resolve()
ONNX = OUT / "eye_state_mobilenetv3s.onnx"

model = build_model(pretrained=False)
model.load_state_dict(torch.load(OUT / "eye_state_mobilenetv3s.pt", map_location="cpu"))
model.eval()
torch.onnx.export(model, torch.zeros(1, 3, 64, 64), str(ONNX), opset_version=17, input_names=["input"],
                  output_names=["logits"], dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
m = onnx.load(str(ONNX))
for k, v in (("labels", "open,closed"), ("preprocessing", "gray64_imagenet")):
    p = m.metadata_props.add()
    p.key, p.value = k, v
onnx.checker.check_model(m)
onnx.save(m, str(ONNX))

df = pd.read_csv(OUT / "splits.csv")
sample = df[df.split == "test"].sample(100, random_state=0)
x = to_input(list(load_images(sample.path.tolist())))
with torch.no_grad():
    pt = model(torch.from_numpy(x)).numpy()
sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
on = sess.run(["logits"], {"input": x})[0]
diff = float(np.abs(pt - on).max())
i, o = sess.get_inputs()[0], sess.get_outputs()[0]
info = dict(onnx=str(ONNX), max_abs_diff=diff, ok=diff < 1e-3, input=[i.name, i.shape], output=[o.name, o.shape],
            metadata={p.key: p.value for p in onnx.load(str(ONNX)).metadata_props})
(OUT / "export_check.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
assert diff < 1e-3
