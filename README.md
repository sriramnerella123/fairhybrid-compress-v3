\# FairHybrid-Compress v3



\*\*Fairness-Aware, Hardware-in-the-Loop, Architecture-Adaptive AI Model Compression Platform\*\*  

\*AicuXora 2027 — AI/ML Problem Statement 08 (IIT Hyderabad)\*



> \*"Smaller AI should not mean less accurate, less fair, or less efficient AI."\*  

> \*\*Diagnose · Compress · Explain · Certify · Optimise · Deploy\*\*



\---



\## 1. Project Overview \& Problem Statement



Standard neural network compression (magnitude pruning + uniform INT8 quantization) optimizes aggregate accuracy and disk size while masking two severe production failures:



1\. \*\*Silent Subgroup Fairness Harm:\*\* On \*\*FairFace E2\*\* (5× long-tail imbalance, untouched test `n = 19,540`), conventional 35% magnitude pruning (`B1`) drops overall accuracy by only \*\*−0.44 pp\*\* (`81.62% → 81.18%`), yet spikes Equalized Odds (`EOdd`) from \*\*`0.1452 → 0.1658`\*\* (`95% upper CI: 0.2047`) and lowers Worst-Group Accuracy (`WGA`) by \*\*−1.21 pp\*\* (`79.74% → 78.53%`), causing \*\*1,420\*\* Teacher→Pruned regressions.

2\. \*\*Hardware-Blind Latency Reversals:\*\* On an \*\*Intel Core i7-13700HX\*\* CPU (`AVX2 = True`, `AVX-512 VNNI = False`), Static QDQ INT8 runs \*\*1.11× slower\*\* (`9.86 ms`) than physically pruned FP32 ONNX (`8.87 ms`) due to software emulation — despite cutting disk size \*\*9.43×\*\* (`89.68 → 9.51 MB`).



\*\*FairHybrid-Compress v3\*\* solves both problems inside one closed-loop platform combining physical fairness-aware pruning, real silicon benchmarking, statistical certification, domain-adaptive release gating, and one-click runtime packaging.



\---



\## 2. Six-Stage Closed-Loop Architecture



```text

Pretrained Model + Splits + Target Hardware ISA + Budgets

&#x20;                        │

&#x20; \[01 DIAGNOSE] → \[02 COMPRESS] → \[03 EXPLAIN] → \[04 CERTIFY] → \[05 OPTIMISE] → \[06 DEPLOY]

&#x20;                       ▲                              │                │

&#x20;                       └────── Closed-Loop Feedback: BLOCK or ISA Slowdown ─────┘

```



\- \*\*Pure-Python Windows Frontend:\*\* 19-section Streamlit Audit Studio (`dashboard/app.py`) with zero PyTorch DLL dependency.

\- \*\*WSL2 CUDA Worker Bridge:\*\* Heavy PyTorch/CUDA pruning, KD recovery, and NVML GPU profiling run seamlessly in Ubuntu-24.04 (`\~/.venv\_fh`).

\- \*\*Reproducible Artifact Bus:\*\* Every audit writes structured logs under `results/\*.csv` and `\*.json`, plus deployable bundles under `artifacts/`.



\---



\## 3. Core Algorithms \& Technical Approach



| Stage | Technique | Role |

| :--- | :--- | :--- |

| \*\*A. Physical Pruning\*\* | Per-group \*\*CVaR-Taylor\*\* (`α = 0.30`) + \*\*DepGraph\*\* (`round\_to = 8`) | Scores each channel by top-30% worst-group sensitivity on `audit\_cal` (top-2 of 7 groups), aligned to AVX2 SIMD width. |

| \*\*B. Fairness Recovery\*\* | \*\*GroupDRO\*\* + Adaptive-T \*\*KD\*\* (`α\_kd = 0.40`) + Dual Lagrangian \*\*EOdd\*\* | Recovers accuracy while penalizing validation `EOdd` above target `τ` (`λ\_EOdd` updated on Validation only). |

| \*\*C. Mixed Precision\*\* | Layer-wise \*\*KL + \\|ΔEntropy\\|\*\* sensitivity screening | Retains top-20% most sensitive Conv2d layers (`conv1`, residual downsamples) in FP32 to suppress rounding flips. |

| \*\*D. Certification\*\* | Stratified paired bootstrap (`B = 1,000`) + Holm–Bonferroni McNemar | Tests `EOdd`, `EOpp1`, `WGA`, and accuracy non-inferiority on identical resamples of the untouched test split. |

| \*\*E. Drift Defense\*\* | \*\*CUSUM\*\* + \*\*Probability PSI\*\* across 6 shift windows (`T1–T6`) | Flags silent accuracy collapse where raw `EOdd` artificially shrinks (`T6`: `0.042` at \~54% acc; `PSI = 9.33`). |



\---



\## 4. Key Features



\- \*\*AI Compression Doctor\*\* (`src/compression/compression\_doctor.py`): Scores suitability (`87/100` ResNet-50 vs. `47/100` BERT), flags skip/depthwise fragility and non-VNNI CPUs, and hands prescriptions to the compression engine.

\- \*\*Architecture-Adaptive Compression Engine\*\* (`src/compression/universal\_engine.py`): 7-stage routing across \*\*CNNs\*\* (ResNet, VGG, MobileNet/EfficientNet), \*\*Transformers\*\* (BERT, ViT), and \*\*Detection\*\* (YOLO), with extensible \*\*LLM (INT4/LoRA)\*\* and \*\*Generative\*\* roadmap tracks.

\- \*\*Explainable Compression Audit\*\* (`experiments/run\_explainable\_compression.py`): Maps all 53 ResNet-50 Conv2d layers, isolates 419 CVaR-protected channels, and traces exact per-group flip/regression counts.

\- \*\*Multi-Hardware Optimizer \& Energy Profiler\*\* (`src/hardware/multi\_hw\_optimizer.py`): Evaluates 6 silicon targets (`Measured` host Intel CPU \& RTX 5050 vs. `Roofline-Projected` AMD, ARM, Mobile, Edge NPU) plus live `nvidia-smi` NVML power sampling.

\- \*\*7-Axis Compression Battle Arena \& 5D TOPSIS\*\* (`src/evaluation/battle\_arena.py`): Compares Accuracy, Fairness (`EOdd`), `WGA`, Size, Speed, Energy, and Flip Stability in a radar chart and 1v1 duel (`14 / 23` candidates Pareto optimal).

\- \*\*Fairness Guardian Safety Gate\*\* (`src/evaluation/fairness\_guardian.py`): Automatically fires `PASS/WARN/BLOCK` before deployment; switches to \*\*Cosine Similarity, Top-1 Agreement, Logit MAE, and perturbation probes\*\* for non-demographic models.

\- \*\*One-Click 5-Runtime Deployment\*\* (`src/deployment/exporter.py`): Generates verified ZIP bundles for \*\*ONNX Runtime\*\* and \*\*PyTorch\*\* (native validated) and \*\*TensorFlow Lite / OpenVINO / TensorRT\*\* (validated source `.onnx` + conversion script packs).



\---



\## 5. Dataset \& Leakage-Free Protocol



Evaluated on \*\*FairFace E2\*\* (5× long-tail minority downsampling in training), strictly split into \*\*4 isolated sets\*\*: `Train` → `audit\_cal` (Taylor/KL/QDQ calibration only) → `Validation` (dual Lagrangian updates \& gating) → \*\*Untouched Test (`n = 19,540`)\*\*:



| Subgroup | Test Support | Share |

| :--- | :---: | :---: |

| White | 3,722 | 19.0% |

| Latino\_Hispanic | 2,998 | 15.3% |

| East Asian | 2,769 | 14.2% |

| Indian | 2,766 | 14.2% |

| Black | 2,758 | 14.1% |

| Southeast Asian | 2,442 | 12.5% |

| Middle Eastern | 2,085 | 10.7% |

| \*\*Total (7 Race × 2 Gender)\*\* | \*\*19,540\*\* | \*\*100.0%\*\* |



\---



\## 6. Verified Experimental Results (`seed = 42`, Untouched Test `n = 19,540`)



\*\*Host Testbed:\*\* Intel Core i7-13700HX (`AVX2 = True`, `VNNI = False`, ONNX Runtime 4 threads, Batch=1 p95) \& NVIDIA RTX 5050 Laptop GPU (8 GB VRAM, CUDA, NVML 40 ms polling).



| Model Variant | Params | Disk Size (vs. B0) | Test Acc | Test WGA | Test EOdd (95% CI) | Flip vs. FP32 | Intel ONNX p95 (vs. B0) |

| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |

| `B0` (Teacher FP32) | 23.51M | 89.68 MB (`1.00×`) | 0.8162 | 0.7974 | 0.1452 `\[0.1216, 0.1783]` | 0.00% | 18.34 ms (`1.00×`) `\[Measured]` |

| `B1` (Conv. Pruned 35%) | 9.61M | 36.65 MB (`2.45×`) | 0.8118 | 0.7853 | 0.1658 `\[0.1422, 0.2047]` | 0.00% | 7.96 ms (`2.30×`) `\[Measured]` |

| \*\*`B7a` (FairHybrid FP32) ★\*\* | \*\*9.61M\*\* | \*\*36.61 MB (`2.45×`)\*\* | \*\*0.8126\*\* | \*\*0.7904\*\* | \*\*0.1410 `\[0.1077, 0.1751]`\*\* | \*\*0.00%\*\* | \*\*8.87 ms (`2.07×`) `\[Measured]`\*\* |

| `B7a` (Mixed-INT8, Top-20%) | 9.61M | 11.06 MB (`8.11×`) | 0.8113 | 0.7880 | 0.1429 | 0.51% | 9.76 ms (`1.88×`) `\[ISA-Modeled]` |

| `B7a` (Static QDQ INT8) | 9.61M | 9.51 MB (`9.43×`) | 0.8124 | 0.7899 | 0.1449 | 1.93% | 9.86 ms (`1.86×`) `\[Measured]` |



\- \*\*Statistical Honesty (`B = 1,000` paired bootstrap):\*\* `B7a` vs. `B1` `ΔEOdd = −0.0248` (`p₁ₛ = 0.039`, `p₂ₛ = 0.078`); `B7a` meets the Teacher-anchored `0.180` cap (`0.1751 ≤ 0.180`) while `B1` exceeds it (`0.2047`). Accuracy is non-inferior to `B0` (`ΔAcc = −0.36 pp`, CI `\[−0.90, +0.13 pp]`, McNemar `p = 0.1738`).

\- \*\*Explainable Pruning:\*\* `9,512 / 26,560` channels (`35.8%`) removed; `419` CVaR-protected; `60` fewer regressions vs. `B1` (`1,420 → 1,360`, White `−45`, Black `−22`). \*(Note: `24/64` channels in `conv1` pruned in `B7a`; kept in FP32 during Stage C Mixed-INT8.)\*

\- \*\*Energy Efficiency:\*\* RTX 5050 Batch=32 `\[NVML Measured]`: `129.28 → 52.73 mJ/img` (`−59.2%`, `2.45×` FPS/W, `2.50×` Fairness/W). Intel CPU 4T `\[TDP-Modeled]`: `513.5 → 195.1 mJ/img` ONNX-to-ONNX (`−62.0%`).

\- \*\*Architecture-Adaptive Mechanics Presets `\[Untrained — Size/Latency Only]`:\*\* VGG-16 (`527.8 → 97.9 MB`, `2.32×`), ResNet-50 (`97.8 → 44.4 MB`, `1.71×`), MiniYOLO (`5.15 → 2.40 MB`, `2.11×`), ViT-B/16 (`330.3 → 166.1 MB`, `1.74×`), MiniBERT (`42.3 → 36.1 MB`, `1.32×`).



\---



\## 7. Quick Start



```bash

\# 1. Clone and install lightweight dashboard dependencies (no PyTorch required)

git clone \[https://github.com/](https://github.com/)<YOUR\_USERNAME>/<YOUR\_REPO\_NAME>.git

cd fairhybrid-compress-v3

python -m venv .venv

.venv\\Scripts\\activate              # Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt



\# 2. Launch the 19-section Streamlit Audit Studio

python -m streamlit run dashboard/app.py

```



Open \*\*`http://localhost:8501`\*\*. For full PyTorch/CUDA compression, training, and WSL2 setup, see \*\*\[INSTALL.md](INSTALL.md)\*\*.



\---



\## 8. Repository Structure



```text

fairhybrid-compress-v3/

├── configs/                 # FairFace E2 \& experiment YAML configs

├── data/                    # Dataset loaders \& split utilities

├── src/

│   ├── models/              # ResNet-50 wrapper \& model helpers

│   ├── fairness/            # CVaR-Taylor, GroupDRO, dual EOdd loss

│   ├── compression/         # Compression Doctor, structured prune, adaptive engine

│   ├── evaluation/          # Bootstrap audit, Fairness Guardian, Battle Arena

│   ├── hardware/            # Multi-HW ISA optimizer \& NVML energy profiler

│   └── deployment/          # 5-runtime ZIP export packager

├── experiments/             # Training, 3-seed confirmation \& explainability scripts

├── results/                 # Reproducible CSV/JSON audit \& benchmark artifacts

├── dashboard/app.py         # 19-section interactive Streamlit studio

├── requirements.txt         # Pure-Python dashboard dependencies

├── INSTALL.md               # Detailed Windows + WSL2 CUDA setup guide

└── README.md

```



\---



\## 9. Limitations \& Roadmap



\- \*\*Fairness Impossibility Theorem\*\* (\*Kleinberg et al., ITCS 2017; Chouldechova, 2017\*): Simultaneous calibration, TPR parity, and FPR parity cannot hold under unequal base rates; this platform enforces explicit `EOdd` bounds plus intersectional FairVis audits.

\- \*\*Unattached Edge Silicon:\*\* AMD Zen 4, ARM NEON, Mobile SoC, and Edge NPU latencies are Roofline-projected; next milestone runs native benchmarks on Raspberry Pi 5 and NVIDIA Jetson Orin.

\- \*\*Multi-Seed Power \& Trained Presets:\*\* Pool 3+ seeds beyond `seed = 42` (`p₂ₛ = 0.078`), add dataset-backed KD recovery for trained YOLO/BERT/ViT models, and extend to INT4+LoRA (LLMs) and step distillation (generative models).



\---



\## 10. Pretrained Artifacts \& Deliverables



Heavy model weights (`.pt` / `.onnx` / `.zip`) are excluded from Git via `.gitignore` and hosted separately:

\- \*\*Artifacts Folder (Google Drive):\*\* `<ADD\_PUBLIC\_DRIVE\_LINK>` (`teacher\_e2.pt`, `B7a\_e2\_s42\_fp32.onnx`, `B7a\_e2\_s42\_int8.onnx`, `deploy\_B7a\_FP32\_onnx.zip`)

\- \*\*Live Hosted Demo:\*\* `<ADD\_STREAMLIT\_CLOUD\_URL>`

\- \*\*3-Minute Demo Video:\*\* `<ADD\_VIDEO\_LINK>`

