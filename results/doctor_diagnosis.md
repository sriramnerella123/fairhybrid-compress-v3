# AI Compression Doctor — Diagnostic Report

- **Model Source:** Reconstructed ResNet-50 from state_dict
- **Model Architecture:** ResNet-50 / ResNet (CNN (Residual))
- **Parameters:** 23,510,081 (23.51M)
- **Original Size (Disk / FP32 Params):** 89.99 MB / 89.68 MB
- **Compute Complexity:** 4.09 GMACs (8.17 GFLOPs, batch=1)
- **Baseline CPU Latency (p95, 4T):** 37.51 ms (34.6 FPS)
- **Compression Suitability:** **Highly Suitable** (Score: 87/100)

## Parameter & Weight Health Vitals
- Conv2d (standard): `99.8%` | Depthwise Conv2d: `0.0%` | Linear: `0.0%` | Embedding: `0.0%`
- Low-energy filters (<0.75× layer median): `8.0%` | Weight-norm CV: `0.193`
- Protected sensitive layers detected: `conv1, fc, layer1.0.downsample.0, layer2.0.downsample.0, layer3.0.downsample.0, layer4.0.downsample.0`

## Recommended Actions
### 1. Fairness-Aware Structured Channel Pruning (CVaR-Taylor) (Primary)
- **Config:** 35% pruning ratio, round_to=8, protect conv1 & fc
- **Why:** 99.8% of all 23.51M parameters sit in 53 standard Conv2d layers (0 fragile depthwise layers, 4.09 GMACs), with weight-norm CV=0.193 and 8.0% filters below 0.75× layer median. Because this is a demographic/FairFace binary ResNet-50, CVaR-Taylor prevents deleting rare minority-sensitive channels.
- **Expected Impact:** ~59% parameter reduction (~9.6M params) & ~1.9–2.1× faster CPU FP32 inference.

### 2. Static QDQ INT8 Quantization (with Sensitive-Layer Protection) (High)
- **Config:** Per-channel INT8 weights; protect stem & downsample skip connections in FP32
- **Why:** 99.8% of parameters are Conv2d layers (89.99 MB on disk) with 4 residual downsample skip connections that are most sensitive to rounding drift. On non-VNNI AVX2 CPUs like your host CPU, INT8 cuts disk footprint ~4× (down to ~9.5–11.1 MB) but can run slower than pruned FP32 via software emulation. Benchmark FP32 vs INT8 before deploying.
- **Expected Impact:** ~3.3–3.9× smaller vs. pruned FP32 (~8–9.5× total vs. 90 MB teacher); keeping top 20% sensitive layers FP32 cuts flip drift sharply.

### 3. Knowledge Distillation (Teacher → Pruned Student) (High)
- **Config:** GroupDRO + Adaptive-Temperature KD (alpha_kd=0.40)
- **Why:** Removing 35% of capacity from a 23.51M-parameter model (p95 baseline 37.51 ms) causes measurable decision-boundary shift without fine-tuning. Distilling soft logits from the original 90.0 MB teacher recovers lost accuracy and dark-knowledge calibration.
- **Expected Impact:** Typically recovers 1–3+ pp accuracy lost during pruning and stabilizes subgroup TPR/FPR.

### 4. Cross-Runtime CPU & Hardware Benchmarking (High)
- **Config:** Compare PyTorch vs. ONNX Runtime (threads=4, batch=1 p50/p95) across FP32 & INT8
- **Why:** Baseline eager PyTorch CPU p95 is 37.51 ms (34.6 img/s) on 13th Gen Intel(R) Core(TM) i7-13700HX (AVX2=True, VNNI=False) + NVIDIA GeForce RTX 5050 Laptop GPU. Theoretical FLOPs reductions do not map 1:1 to real latency—especially on non-VNNI CPUs or kernel-launch-bound GPUs at batch=1—so empirical p95 measurement is essential.
- **Expected Impact:** Verifies true end-to-end speedup (ONNX Runtime alone often adds ~2× over eager PyTorch on CPU).

### 5. Uncertainty-Aware Sensitive-Layer Protection (Recommended)
- **Config:** Keep top ~20% KL-sensitive layers in FP32 (starting with conv1, fc, layer1.0.downsample.0)
- **Why:** Early stem and skip-connection downsample layers (4 detected) amplify quantization error downstream across the residual trunk. Protecting them in FP32 costs minimal memory while preserving prediction stability.
- **Expected Impact:** ~70%+ fewer quantization prediction flips for only ~1–2 MB overhead.

## Contraindications / Warnings
- Host CPU (13th Gen Intel(R) Core(TM) i7-13700HX) lacks AVX-512 VNNI: Static QDQ INT8 saves ~4× storage, but pruned FP32 ONNX is typically faster for CPU batch-1 latency.