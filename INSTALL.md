# Installation & Setup Guide — FairHybrid-Compress v3

This guide covers both:
1. **Option A — Dashboard & Governance Mode (Recommended, ~2 min):** Pure-Python Windows/Linux/macOS setup requiring **no PyTorch or GPU** to explore all 19 interactive Streamlit sections, Fairness Guardian, Battle Arena, Multi-HW Optimizer, and deployment configs.
2. **Option B — Full AI/ML Execution Mode (Windows 11 + WSL2 Ubuntu-24.04 CUDA):** Complete PyTorch, `torch-pruning`, ONNX export, and live NVML energy benchmarking setup.

---

## Prerequisites

- **OS:** Windows 11 (recommended with WSL2 Ubuntu-24.04 for full CUDA compression) or Linux/macOS
- **Python:** 3.10+ (tested on Python 3.11 / 3.12)
- **Git:** Installed and accessible on `PATH`
- **Optional (Full CUDA Mode):** NVIDIA GPU with CUDA drivers + WSL2 (`nvidia-smi` working inside Ubuntu-24.04)

---

## Option A: Lightweight Dashboard Setup (Pure Python)

### Windows CMD
```bat
git clone [https://github.com/sriramnerella123/fairhybrid-compress-v3.git](https://github.com/sriramnerella123/fairhybrid-compress-v3.git)
cd fairhybrid-compress-v3

python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

set PYTHONNOUSERSITE=
python -m streamlit run dashboard\app.py
```

### Linux / macOS
```bash
git clone [https://github.com/sriramnerella123/fairhybrid-compress-v3.git](https://github.com/sriramnerella123/fairhybrid-compress-v3.git)
cd fairhybrid-compress-v3

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

python3 -m streamlit run dashboard/app.py
```

Open **`http://localhost:8501`** in your browser. All pre-computed FairFace E2 results in `results/` load automatically.

---

## Option B: Full PyTorch / CUDA Setup (WSL2 Ubuntu-24.04)

> **Why WSL2 on Windows 11?** Windows 11 Smart App Control can block unsigned PyTorch DLLs (`shm.dll`). Running the lightweight UI natively on Windows while bridging PyTorch/CUDA workloads to WSL2 Ubuntu-24.04 keeps both fast and portable.

### 1. System Packages (Inside WSL Ubuntu-24.04)
```bash
sudo apt update && sudo apt install -y python3-venv python3-pip git curl build-essential
```

### 2. Create Dedicated Python Environment (`~/.venv_fh`)
```bash
python3 -m venv ~/.venv_fh
source ~/.venv_fh/bin/activate
pip install --upgrade pip
```

### 3. Install PyTorch (CUDA) & Core ML Dependencies
```bash
# Install PyTorch matching your CUDA runtime (verify at pytorch.org if needed)
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)

# Install compression, fairness auditing, ONNX, and dashboard dependencies
pip install torch-pruning onnx onnxruntime scikit-learn datasets \
            streamlit pandas numpy plotly pyyaml pillow matplotlib scipy
```

### 4. Verify GPU & Environment
```bash
nvidia-smi
python3 -c "import torch, onnxruntime; print('CUDA:', torch.cuda.is_available(), '| ORT:', onnxruntime.__version__)"
```

### 5. Navigate to Project & Run Streamlit from WSL
```bash
cd "/mnt/c/Users/srira/OneDrive/Dokumen/AI_model_compression/fairhybrid-compress-v3"
source ~/.venv_fh/bin/activate
python3 -m streamlit run dashboard/app.py
```

---

## Downloading Pretrained Artifacts (Optional for Re-Auditing)

Heavy model binaries are excluded from Git. Download them from [Google Drive (`FairHybrid-Compress-v3_AicuXora2027`)](https://drive.google.com/drive/folders/18Y89yi5-TguiMrJcrsTB9m3cXLC_QJvI?usp=sharing) and place them as follows:

```text
fairhybrid-compress-v3/
└── artifacts/
    ├── teacher_e2.pt
    ├── teacher_e2_fp32.onnx
    ├── B7a_e2_s42_int8.onnx
    └── deployments/
        └── deploy_B7a_FP32_onnx.zip   # contains B7a_e2_s42_fp32.onnx
```

---

## Running Key Experiment & Audit Scripts

Run inside WSL with `source ~/.venv_fh/bin/activate`:

```bash
# Reproduce channel-level explainability audit
python3 experiments/run_explainable_compression.py

# Run 3-seed confirmation check for FairHybrid B7a
python3 experiments/run_3seed_confirm.py --scenario e2 --prune-ratio 0.35 --variants B7a
```

---

## Using the One-Click Deployment Bundle (`deploy_B7a_FP32_onnx.zip`)

Unzip `deploy_B7a_FP32_onnx.zip` on any target CPU machine:

```bash
unzip deploy_B7a_FP32_onnx.zip -d deploy_b7a
cd deploy_b7a
pip install -r requirements_onnx.txt
python infer_onnx.py
```

Target conversion scripts for **TensorFlow Lite**, **OpenVINO**, and **NVIDIA TensorRT** are included in the ZIP's README when cross-compiling on target systems.

---

## Troubleshooting

| Issue | Fix |
| :--- | :--- |
| `WinError` / blocked `shm.dll` on Windows | Use **Option A** (pure-Python Windows UI) for the dashboard and **Option B** (WSL2 Ubuntu-24.04) for PyTorch/CUDA jobs. |
| `ModuleNotFoundError: No module named 'streamlit'` | Make sure the virtual environment is activated (`.venv\Scripts\activate` or `source ~/.venv_fh/bin/activate`), then re-run `pip install -r requirements.txt`. |
| Conflicting user-site packages on Windows | Run `set PYTHONNOUSERSITE=` before `python -m streamlit run dashboard\app.py`. |
| `nvidia-smi` fails or `CUDA: False` in WSL | Update Windows NVIDIA drivers and confirm WSL2 kernel is current (`wsl --update` in PowerShell). |
| CPU energy shows `[TDP-MODELED]` | Expected inside WSL2, which does not expose `/sys/class/powercap/intel-rapl`. GPU energy uses live NVML polling via `nvidia-smi`. |