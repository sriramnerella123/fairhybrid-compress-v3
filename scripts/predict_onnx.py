import numpy as np
import onnxruntime as ort
from PIL import Image

sess = ort.InferenceSession("artifacts/B7a_e2_s42_fp32.onnx", providers=["CPUExecutionProvider"])

img = Image.open("face.jpg").convert("RGB").resize((224, 224))
x = np.asarray(img, dtype=np.float32) / 255.0
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
x = ((x - mean) / std).transpose(2, 0, 1)[None, ...]  # (1, 3, 224, 224)

logit = float(sess.run(None, {sess.get_inputs()[0].name: x})[0].reshape(-1)[0])
prob_ge30 = 1.0 / (1.0 + np.exp(-logit))
print("Age >= 30" if prob_ge30 >= 0.5 else "Age < 30", f"({prob_ge30:.3f})")