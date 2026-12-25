from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.battle_arena import compute_arena_scores, save_selected_champion
from src.hardware.auto_selector import detect_hardware, preset_profile, recommend_compression
from src.hardware.multi_hw_optimizer import (
    HARDWARE_TARGETS,
    PRIORITY_WEIGHTS,
    build_all_hardware_summary,
    optimize_for_hardware,
)
from src.deployment.exporter import (
    DEPLOYMENT_TARGETS,
    build_deployment_bundle,
    detect_available_runtimes,
    load_catalog_with_universal,
)
from src.evaluation.fairness_guardian import (
    DEMOGRAPHIC_MODELS,
    evaluate_demographic_guardian,
    evaluate_task_quality_guardian,
    save_guardian_report,
)

def _run_wsl_fallback(script_rel: str, cmd_args: list[str], native_exc: Exception) -> tuple[bool, str]:
    """Runs a PyTorch script inside WSL Ubuntu-24.04 when native Windows blocks torch DLLs."""
    proj_win = Path(__file__).resolve().parents[1]
    if sys.platform != "win32" or not proj_win.drive:
        return False, f"Native execution failed: {native_exc}"
    drive = proj_win.drive[0].lower()
    proj_wsl = f"/mnt/{drive}" + str(proj_win)[2:].replace("\\", "/")
    arg_str = " ".join(f'"{a}"' for a in cmd_args)
    wsl_cmd = [
        "wsl",
        "-d",
        "Ubuntu-24.04",
        "bash",
        "-lc",
        f'cd "{proj_wsl}" && source ~/.venv_fh/bin/activate && python3 {script_rel} {arg_str}',
    ]
    proc = subprocess.run(wsl_cmd, capture_output=True, text=True)
    if proc.returncode == 0:
        return True, ""
    return False, f"Native error: {native_exc}\nWSL error: {proc.stderr or proc.stdout}"


st.set_page_config(page_title="FairHybrid-Compress v3 — PS-08", layout="wide")
st.title("FairHybrid-Compress v3 — Hardware & Fairness Audit Dashboard")
st.caption(
    "AICUXORA 2027 (AI/ML PS-08) | ResNet-50 on FairFace E2 (5x Long-Tail) | "
    "CPU: Intel Core i7-13700HX (AVX2, no VNNI)"
)

# --- PRE-COMPRESSION CHECKUP: AI Compression Doctor ---
st.header("AI Compression Doctor — Pre-Compression Diagnostic Examination")
st.caption(
    "Examines architecture, parameter shares, MACs/FLOPs, layer redundancy, fragile skip/depthwise layers, "
    "and target hardware before compressing—explaining exactly why each technique is recommended."
)

doc_c1, doc_c2, doc_c3 = st.columns([2.1, 1.3, 1.1])
with doc_c1:
    doc_source = st.selectbox(
        "Model to Diagnose",
        [
            "Local Project Model: artifacts/teacher_e2.pt (ResNet-50 FairFace)",
            "Preset: ResNet-50",
            "Preset: VGG-16",
            "Preset: MobileNet",
            "Preset: EfficientNet",
            "Preset: YOLO",
            "Preset: BERT",
            "Preset: Vision Transformer",
            "Preset: Custom PyTorch",
            "Upload Custom PyTorch (.pt / .pth)",
        ],
        key="doc_source_select",
    )
with doc_c2:
    doc_hw_target = st.selectbox(
        "Target Deployment Check",
        ["Full Machine (CPU + GPU)", "CPU-Only Target"],
        key="doc_hw_select",
    )
with doc_c3:
    doc_threads = st.number_input("Benchmark Threads", min_value=1, max_value=16, value=4, step=1, key="doc_threads")

doc_upload = None
if doc_source == "Upload Custom PyTorch (.pt / .pth)":
    doc_upload = st.file_uploader("Upload PyTorch model for diagnosis (.pt / .pth)", type=["pt", "pth"], key="doc_uploader")

if st.button("Run Diagnostic Examination", type="primary", key="btn_run_doctor"):
    with st.spinner("Running AI Compression Doctor checkup (Architecture → Vitals → FLOPs → Hardware → Prescription)..."):
        cmd_args = ["--threads", str(int(doc_threads))]
        if doc_hw_target == "CPU-Only Target":
            cmd_args.append("--cpu-only-target")

        preset_arg = None
        upload_arg = None
        if doc_source.startswith("Local Project Model:"):
            upload_arg = "artifacts/teacher_e2.pt"
            cmd_args += ["--upload", upload_arg]
        elif doc_source == "Upload Custom PyTorch (.pt / .pth)":
            if doc_upload is None:
                st.error("Please upload a .pt or .pth file first.")
                st.stop()
            up_dir = Path("artifacts/uploads")
            up_dir.mkdir(parents=True, exist_ok=True)
            doc_up_path = up_dir / doc_upload.name
            doc_up_path.write_bytes(doc_upload.getbuffer())
            upload_arg = str(doc_up_path).replace("\\", "/")
            cmd_args += ["--upload", upload_arg]
        else:
            preset_arg = doc_source.replace("Preset: ", "")
            cmd_args += ["--preset", preset_arg]

        ran_ok = False
        err_msg = ""
        try:
            from src.compression.compression_doctor import run_diagnostic_exam

            run_diagnostic_exam(
                preset=preset_arg,
                upload_path=upload_arg,
                threads=int(doc_threads),
                cpu_only_target=(doc_hw_target == "CPU-Only Target"),
            )
            ran_ok = True
        except Exception as native_exc:
            ran_ok, err_msg = _run_wsl_fallback("src/compression/compression_doctor.py", cmd_args, native_exc)

        if not ran_ok:
            st.error(err_msg)

doc_json_path = Path("results/doctor_diagnosis.json")
doc_md_path = Path("results/doctor_diagnosis.md")
if doc_json_path.exists():
    drep = json.loads(doc_json_path.read_text(encoding="utf-8"))
    mp = drep["model_profile"]
    vit = drep["vitals"]
    bp = drep["baseline_perf"]
    diag = drep["diagnosis"]
    hw_t = drep["target_hardware"]

    st.subheader("Model Diagnostic Report")
    dm1, dm2, dm3, dm4, dm5 = st.columns(5)
    dm1.metric("Model Architecture", mp["detected_architecture"].split(" / ")[0])
    dm2.metric("Parameters", f"{mp['total_params'] / 1e6:.2f}M")
    dm3.metric("Original Size", f"{bp['disk_size_mb']:.2f} MB", f"{bp['gmacs']:.2f} GMACs")
    dm4.metric("Baseline CPU p95", f"{bp['p95_ms']:.2f} ms", f"{bp['throughput_fps']:.1f} FPS")
    dm5.metric("Suitability", diag["suitability_label"].split(" (")[0], f"Score {diag['suitability_score']}/100")

    for w in diag["warnings"]:
        st.warning(w)

    dc_left, dc_right = st.columns([1.3, 1.0])
    with dc_left:
        st.markdown("**Prescribed Compression Actions & Rationale**")
        for act in diag["recommended_actions"]:
            with st.expander(f"[{act['priority']}] {act['action']} — {act['config']}", expanded=True):
                st.write(f"**Why:** {act['why']}")
                st.caption(f"**Expected Impact:** {act['expected_impact']}")
    with dc_right:
        comp_df = pd.DataFrame(
            [
                {"Layer Group": "Standard Conv2d", "Share (%)": vit["conv_param_pct"]},
                {"Layer Group": "Depthwise Conv2d", "Share (%)": vit["depthwise_conv_param_pct"]},
                {"Layer Group": "Linear / FFN", "Share (%)": vit["linear_param_pct"]},
                {"Layer Group": "Embedding", "Share (%)": vit["embedding_param_pct"]},
                {"Layer Group": "Norm Layers", "Share (%)": vit["norm_param_pct"]},
            ]
        )
        comp_df = comp_df[comp_df["Share (%)"] > 0]
        fig_doc = px.pie(
            comp_df,
            names="Layer Group",
            values="Share (%)",
            hole=0.45,
            title=f"Parameter Composition (CV={vit['weight_norm_cv']:.3f}, Weak<0.75×med={vit['low_energy_filters_lt75_med_pct']}%)",
        )
        st.plotly_chart(fig_doc, width="stretch")
        st.info(
            f"**Examined Target:** `{hw_t['cpu_name']}` | `AVX2={hw_t['has_avx2']}`, "
            f"`VNNI={hw_t['has_avx512_vnni']}` | GPU: `{hw_t['gpu_name'] or 'None'}`\n\n"
            f"**Protected Sensitive Layers:** `{', '.join(vit['sensitive_layers'])}` | Exam time: `{drep['elapsed_sec']}s`"
        )

    rx_col1, rx_col2, rx_col3 = st.columns([1.4, 1, 1])
    with rx_col1:
        rx = diag["prescription_for_engine"]
        if st.button(
            f"Apply Doctor's Prescription ({int(rx['prune_ratio']*100)}% + {rx['quant']})",
            key="btn_apply_rx",
        ):
            with st.spinner("Sending Doctor's prescription to Universal Compression Engine..."):
                cmd_args = [
                    "--goal", rx["goal"],
                    "--quant", rx["quant"],
                    "--prune-ratio", str(rx["prune_ratio"]),
                ]
                if drep["target_mode"] == "upload":
                    cmd_args += ["--upload", drep["target_value"]]
                else:
                    cmd_args += ["--preset", drep["target_value"]]

                try:
                    from src.compression.universal_engine import run_universal_pipeline

                    run_universal_pipeline(
                        preset=None if drep["target_mode"] == "upload" else drep["target_value"],
                        upload_path=drep["target_value"] if drep["target_mode"] == "upload" else None,
                        goal=rx["goal"],
                        override_prune=float(rx["prune_ratio"]),
                        override_quant=rx["quant"],
                    )
                    st.success("Prescription applied! Scroll down to the Universal Compression Engine for results & download.")
                except Exception as native_exc:
                    ran_ok, err_msg = _run_wsl_fallback("src/compression/universal_engine.py", cmd_args, native_exc)
                    if ran_ok:
                        st.success("Prescription applied via WSL! Scroll down to download the compressed model.")
                    else:
                        st.error(err_msg)
    with rx_col2:
        st.download_button(
            "Download Report (JSON)",
            doc_json_path.read_bytes(),
            file_name="doctor_diagnosis.json",
            key="dl_doc_json",
        )
    with rx_col3:
        if doc_md_path.exists():
            st.download_button(
                "Download Report (Markdown)",
                doc_md_path.read_bytes(),
                file_name="doctor_diagnosis.md",
                key="dl_doc_md",
            )

st.divider()

# --- HERO FEATURE: Universal Model Compression Engine ---
st.header("Universal Model Compression Engine")
st.caption(
    "Upload any PyTorch model (.pt / .pth) or choose from 8 built-in architectures "
    "(ResNet-50, VGG-16, MobileNet, EfficientNet, YOLO, BERT, ViT, Custom PyTorch) "
    "to auto-detect, analyze, compress, benchmark, and download."
)

u_col1, u_col2, u_col3, u_col4 = st.columns([1.8, 1.3, 1.1, 1.1])
with u_col1:
    u_source = st.selectbox(
        "Model Source / Architecture",
        [
            "Preset: ResNet-50",
            "Preset: VGG-16",
            "Preset: MobileNet",
            "Preset: EfficientNet",
            "Preset: YOLO",
            "Preset: BERT",
            "Preset: Vision Transformer",
            "Preset: Custom PyTorch",
            "Upload Custom PyTorch (.pt / .pth)",
        ],
    )
with u_col2:
    u_goal = st.selectbox(
        "Compression Goal",
        ["balanced", "min_size", "max_fidelity"],
        format_func=lambda x: {
            "balanced": "Balanced (Size + Speed + Fidelity)",
            "min_size": "Minimum Footprint (Edge)",
            "max_fidelity": "Maximum Fidelity (Gentle)",
        }[x],
    )
with u_col3:
    u_quant = st.selectbox("Quantization", ["auto", "dynamic_int8", "fp16", "none"])
with u_col4:
    u_prune_opt = st.selectbox("Pruning Ratio", ["Auto", "15%", "25%", "35%", "45%"])

uploaded_model_file = None
if u_source == "Upload Custom PyTorch (.pt / .pth)":
    uploaded_model_file = st.file_uploader("Upload PyTorch model (.pt or .pth)", type=["pt", "pth"])

if st.button("Run 7-Stage Universal Compression", type="primary"):
    with st.spinner("Running 7-stage Universal Compression Engine (Detect → Analyze → Benchmark → Compress → Verify)..."):
        cmd_args = ["--goal", u_goal, "--quant", u_quant]
        if u_prune_opt != "Auto":
            cmd_args += ["--prune-ratio", str(int(u_prune_opt.replace("%", "")) / 100.0)]

        up_path = None
        if uploaded_model_file is not None:
            up_dir = Path("artifacts/uploads")
            up_dir.mkdir(parents=True, exist_ok=True)
            up_path = up_dir / uploaded_model_file.name
            up_path.write_bytes(uploaded_model_file.getbuffer())
            cmd_args += ["--upload", str(up_path).replace("\\", "/")]
        elif u_source.startswith("Preset: "):
            cmd_args += ["--preset", u_source.replace("Preset: ", "")]
        else:
            st.error("Please upload a .pt or .pth file first.")
            st.stop()

        ran_ok = False
        err_msg = ""
        try:
            from src.compression.universal_engine import run_universal_pipeline

            pr_val = None if u_prune_opt == "Auto" else int(u_prune_opt.replace("%", "")) / 100.0
            run_universal_pipeline(
                preset=None if uploaded_model_file else u_source.replace("Preset: ", ""),
                upload_path=str(up_path) if up_path is not None else None,
                goal=u_goal,
                override_prune=pr_val,
                override_quant=u_quant,
            )
            ran_ok = True
        except Exception as native_exc:
            ran_ok, err_msg = _run_wsl_fallback("src/compression/universal_engine.py", cmd_args, native_exc)

        if not ran_ok:
            st.error(err_msg)

u_rep_path = Path("results/universal_report.json")
if u_rep_path.exists():
    rep = json.loads(u_rep_path.read_text(encoding="utf-8"))
    s1 = rep["stage_1_architecture"]
    s2 = rep["stage_2_original_analysis"]
    s3 = rep["stage_3_original_perf"]
    s4 = rep["stage_4_selected_strategy"]
    s5 = rep["stage_5_compression_details"]
    s6 = rep["stage_6_compressed_perf"]

    st.success(
        f"**Stage 1 Detected:** `{s1['detected_architecture']}` ({s1['architecture_family']}) | "
        f"**Strategy:** `{int(s4['prune_ratio']*100)}%` pruning + `{s5['applied_quantization']}` | "
        f"Completed in `{rep['elapsed_sec']}s`"
    )

    um1, um2, um3, um4, um5 = st.columns(5)
    um1.metric("Original → Compressed Size", f"{s6['disk_size_mb']} MB", f"-{s6['size_reduction_pct']}% (from {s3['disk_size_mb']} MB)")
    um2.metric("Compression Ratio", f"{s6['compression_ratio_x']}x")
    um3.metric("p95 Latency (CPU)", f"{s6['p95_ms']} ms", f"{s6['speedup_x']}x vs {s3['p95_ms']} ms")
    um4.metric("Output Cosine Similarity", f"{s6['cosine_similarity']:.4f}")
    um5.metric("Top-1 Agreement", f"{s6['top1_agreement_pct']:.1f}%")

    uc_left, uc_right = st.columns(2)
    with uc_left:
        cmp_df = pd.DataFrame(
            [
                {"Stage": "Original", "Size (MB)": s3["disk_size_mb"], "p95 Latency (ms)": s3["p95_ms"]},
                {"Stage": "Compressed", "Size (MB)": s6["disk_size_mb"], "p95 Latency (ms)": s6["p95_ms"]},
            ]
        )
        fig_u1 = px.bar(
            cmp_df.melt(id_vars="Stage", var_name="Metric", value_name="Value"),
            x="Metric",
            y="Value",
            color="Stage",
            barmode="group",
            title="Before vs. After Universal Compression",
            text_auto=".2f",
        )
        st.plotly_chart(fig_u1, width="stretch")
    with uc_right:
        p_bd = pd.DataFrame(
            [{"Layer Type": k, "Parameters": v} for k, v in s2["param_breakdown"].items()]
        )
        if len(p_bd) > 0:
            fig_u2 = px.bar(
                p_bd,
                x="Layer Type",
                y="Parameters",
                title=f"Stage 2 Parameter Analysis ({s2['total_params']:,} Total Params)",
                text_auto=True,
            )
            st.plotly_chart(fig_u2, width="stretch")

    st.info(
        f"**Stage 4 Auto-Strategy Rationale:** {s4['rationale']}\n\n"
        f"**Stage 5 Execution:** Physical Channel Pruning=`{s5['physical_channel_pruning']}` | "
        f"Pruned Layers=`{s5['pruned_layers_count']}` | Protected Sensitive Layers=`{s5['protected_layers']}` | "
        f"Weight Sparsity=`{s5['weight_sparsity_pct']}%`"
    )

    dl1, dl2 = st.columns(2)
    art_path = Path(rep["stage_7_artifact_path"])
    with dl1:
        if art_path.exists():
            st.download_button(
                f"Download Compressed Model ({art_path.name} — {s6['disk_size_mb']} MB)",
                art_path.read_bytes(),
                file_name=art_path.name,
                type="primary",
            )
    with dl2:
        st.download_button(
            "Download Universal Compression Report (JSON)",
            u_rep_path.read_bytes(),
            file_name="universal_report.json",
        )

st.divider()

# --- Artifact Paths ---
ablation_path = Path("results/ablation_e2.csv")
flip_path = Path("results/flip_audit_e2.json")
test_path = Path("results/test_summary.csv")
ext_path = Path("results/external_baselines_e2.csv")
int_sum_path = Path("results/intersectional_summary_e2.csv")
int_sub_path = Path("results/intersectional_subgroups_e2.csv")
unc_sum_path = Path("results/uncertainty_summary_e2.csv")
unc_lay_path = Path("results/uncertainty_layers_e2.csv")
unc_grp_path = Path("results/uncertainty_by_group_e2.csv")
search_path = Path("results/auto_search_e2.csv")
xdev_path = Path("results/cross_device_bench_e2.csv")
exp_lay_path = Path("results/explain_layers_e2.csv")
exp_ch_path = Path("results/explain_channels_e2.csv")
exp_imp_path = Path("results/explain_prediction_impact_e2.csv")
exp_case_path = Path("results/explain_sample_cases_e2.csv")
cert_sum_path = Path("results/fairness_cert_summary_e2.csv")
cert_pair_path = Path("results/fairness_cert_paired_e2.csv")
cert_sub_path = Path("results/fairness_cert_subgroups_e2.csv")
energy_path = Path("results/energy_audit_e2.csv")
monitor_path = Path("results/continual_monitor_e2.csv")
mo_cand_path = Path("results/multi_obj_candidates_e2.csv")
mo_prof_path = Path("results/multi_obj_profiles_e2.csv")
mhw_rec_path = Path("results/multi_hw_recommendations_e2.csv")
arena_csv_path = Path("results/battle_arena_scores_e2.csv")

if not ablation_path.exists():
    st.error("results/ablation_e2.csv not found. Run experiments/run_ablation_suite.py first.")
    st.stop()

df = pd.read_csv(ablation_path)

# --- Sidebar Feasibility Gate ---
st.sidebar.header("Live Feasibility Gate Controls")
max_lat = st.sidebar.slider("Max FP32 p95 Latency (ms, t=4)", 7.0, 20.0, 10.0, 0.25)
max_eodd = st.sidebar.slider("Max Validation EOdd Gap", 0.10, 0.25, 0.18, 0.005)
min_wga = st.sidebar.slider("Min Worst-Group Accuracy", 0.70, 0.82, 0.77, 0.005)

df["gate"] = df.apply(
    lambda r: "PASS"
    if (r["fp32_t4_p95_ms"] <= max_lat and r["val_eodd"] <= max_eodd and r["val_wga"] >= min_wga)
    else "FAIL",
    axis=1,
)
pass_df = df[df["gate"] == "PASS"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Gate Status", "FEASIBLE" if len(pass_df) > 0 else "INFEASIBLE")
c2.metric("Passing Models", f"{len(pass_df)} / {len(df)}")
c3.metric(
    "Best Speedup (t=4 p95)",
    f"{df.loc[df['variant'] == 'B0', 'fp32_t4_p95_ms'].values[0] / df['fp32_t4_p95_ms'].min():.2f}x",
)
c4.metric("Lowest Flip Rate", f"{df[df['variant'] != 'B0']['flip_rate'].min() * 100:.1f}% (B7a)")

# --- Section 0: Auto Hardware-Aware Compression Advisor ---
st.subheader("0. Auto Hardware-Aware Compression Advisor")
hw_col1, hw_col2, hw_col3 = st.columns([2, 1.3, 1.2])
with hw_col1:
    hw_mode = st.selectbox(
        "Target Hardware Profile",
        [
            "Auto-Detect (This Machine — Full)",
            "Auto-Detect (This Machine — CPU Only)",
            "Laptop CPU (AVX2, no VNNI — i7-13700HX)",
            "Server CPU (AVX-512 VNNI — Intel Xeon)",
            "NVIDIA GPU (Tensor Cores — RTX / T4)",
            "Edge ARM Device (Raspberry Pi / Mobile)",
        ],
    )
with hw_col2:
    hw_priority = st.selectbox(
        "Optimization Goal",
        ["balanced", "min_latency", "min_size", "strict_fairness"],
        format_func=lambda x: {
            "balanced": "Balanced (Latency + Fairness)",
            "min_latency": "Lowest Latency",
            "min_size": "Smallest Model Size (<10 MB)",
            "strict_fairness": "Strictest Fairness (Zero Flip)",
        }[x],
    )
with hw_col3:
    size_cap = st.number_input("Max Model Size (MB, 0 = none)", min_value=0.0, max_value=100.0, value=0.0, step=5.0)

if hw_mode == "Auto-Detect (This Machine — Full)":
    active_hw = detect_hardware(prefer_cpu_only=False)
elif hw_mode == "Auto-Detect (This Machine — CPU Only)":
    active_hw = detect_hardware(prefer_cpu_only=True)
else:
    active_hw = preset_profile(hw_mode)

rec = recommend_compression(active_hw, priority=hw_priority, max_size_mb=(size_cap if size_cap > 0 else None))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Detected Hardware Tier", active_hw.device_tier.upper())
m2.metric("Selected Precision", rec.precision.split(" (")[0])
m3.metric("Pruning Ratio", f"{int(rec.prune_ratio * 100)}% (CVaR-Taylor)")
m4.metric("Expected Size", rec.expected_size_mb.split(" (")[0], f"p95: {rec.expected_p95_ms.split(' (')[0]}", delta_color="off")

st.info(
    f"**Target:** `{rec.target_device}` | **ISA:** `AVX2={active_hw.has_avx2}`, "
    f"`AVX512-VNNI={active_hw.has_avx512_vnni}`, `ARM-DotProd={active_hw.has_arm_dotprod}`\n\n"
    f"**Recommended Artifact:** `{rec.artifact_file}` (`{rec.runtime_provider}`, threads=`{rec.optimal_threads}`)\n\n"
    f"**Expected Performance:** Latency `{rec.expected_p95_ms}` | Size `{rec.expected_size_mb}` | Flip Rate `{rec.expected_flip_rate}`\n\n"
    f"**Why:** {rec.rationale}"
)
st.code(rec.cli_command, language="bash")

# --- Section 1: Pareto Frontier ---
st.subheader("1. Pareto Frontier: Measured Batch-1 CPU Latency vs. Accuracy")
fig = px.scatter(
    df,
    x="fp32_t4_p95_ms",
    y="val_acc",
    color="gate",
    text="variant",
    size="params",
    hover_data=["val_wga", "val_eodd", "fp32_size_mb", "int8_size_mb", "flip_rate"],
    color_discrete_map={"PASS": "#16a34a", "FAIL": "#dc2626"},
    labels={"fp32_t4_p95_ms": "FP32 p95 Latency (ms, threads=4)", "val_acc": "Validation Accuracy"},
)
fig.add_vline(x=max_lat, line_dash="dash", line_color="#475569", annotation_text="Latency Budget")
fig.update_traces(textposition="top center")
st.plotly_chart(fig, width="stretch")

# --- Section 2: Ablation Table ---
st.subheader("2. Full Ablation Table (Validation)")
st.dataframe(df, width="stretch")

# --- Section 3: Prediction-Flip Audit ---
if flip_path.exists():
    st.subheader("3. FP32 -> Static QDQ INT8 Prediction-Flip Audit")
    flips = json.loads(flip_path.read_text(encoding="utf-8"))
    sel = st.selectbox("Select variant for per-group flip breakdown", list(flips.keys()), index=len(flips) - 1)
    frow = flips[sel]
    st.write(
        f"**Overall flips:** {frow['overall_total_flips']} / 1000 ({frow['overall_flip_rate'] * 100:.2f}%) | "
        f"`1 -> 0`: {frow['overall_1_to_0']} | `0 -> 1`: {frow['overall_0_to_1']}"
    )
    st.dataframe(pd.DataFrame(frow["by_group"]), width="stretch")

# --- Section 4: Untouched Test Audit ---
if test_path.exists():
    st.subheader("4. One-Shot Untouched Test Audit (n = 19,540)")
    st.dataframe(pd.read_csv(test_path), width="stretch")

# --- Section 5: External Baselines ---
if ext_path.exists():
    st.subheader("5. External Baselines Comparison (FairFace E2, Same Split)")
    st.caption(
        "B1 and B7a are 3-seed means of physically pruned 9.61M-parameter models. "
        "FairGRAPE-Adapted (zero-masking) and FairQuanti-Adapted (unpruned fake Role-INT8) are single-run (seed=42) adaptations."
    )
    ext_df = pd.read_csv(ext_path)
    st.dataframe(ext_df, width="stretch")

    short_names = {
        "Conventional Structured (B1, 3-seed mean)": "B1 (Conv. Pruned)",
        "FairGRAPE-Adapted (Structured Mask)": "FairGRAPE-Adapted (Mask)",
        "FairQuanti-Adapted (Role-INT8)": "FairQuanti-Adapted (Unpruned)",
        "FairHybrid-Compress v3 (B7a, 3-seed mean)": "B7a — Ours (Pruned)",
    }
    ext_plot = ext_df.copy()
    ext_plot["label"] = ext_plot["method"].map(short_names).fillna(ext_plot["method"])

    fig_pareto = px.scatter(
        ext_plot,
        x="params",
        y="test_eodd",
        color="label",
        text="label",
        hover_data=["method", "test_acc", "test_wga", "val_wga"],
        title="Efficiency vs. Fairness: Active Parameters vs. Untouched Test EOdd (Bottom-Left is Best)",
        labels={"params": "Active Parameters (↓ Smaller)", "test_eodd": "Test EOdd Gap (↓ Fairer)"},
    )
    fig_pareto.update_traces(marker=dict(size=14), textposition="top center", cliponaxis=False)
    fig_pareto.update_xaxes(range=[6_500_000, 27_000_000])
    fig_pareto.update_yaxes(range=[0.118, 0.172])
    fig_pareto.update_layout(showlegend=False, margin=dict(l=50, r=50, t=60, b=40))
    st.plotly_chart(fig_pareto, width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        fig_eodd = px.bar(
            ext_plot,
            x="label",
            y="test_eodd",
            color="label",
            hover_data=["method", "params"],
            title="Untouched Test EOdd (↓ Lower is Fairer)",
            text_auto=".4f",
        )
        fig_eodd.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig_eodd, width="stretch")
    with c_right:
        fig_acc = px.bar(
            ext_plot,
            x="label",
            y="test_acc",
            color="label",
            hover_data=["method", "params"],
            title="Untouched Test Accuracy (↑ Higher is Better)",
            text_auto=".4f",
        )
        fig_acc.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig_acc, width="stretch")

# --- Section 6: Intersectional Fairness (14 Race x Gender Groups) ---
if int_sum_path.exists() and int_sub_path.exists():
    st.subheader("6. Intersectional Fairness Optimization (14 Race × Gender Subgroups)")
    st.caption(
        "Jointly optimizes 14 Race × Gender groups via 14-group CVaR-Taylor pruning, "
        "GroupDRO, and dual Lagrangian EOdd constraints on the untouched test set (n = 19,540)."
    )
    int_sum_df = pd.read_csv(int_sum_path)
    int_sub_df = pd.read_csv(int_sub_path)
    st.dataframe(int_sum_df, width="stretch")

    ic1, ic2 = st.columns(2)
    with ic1:
        melted = int_sum_df.melt(
            id_vars="model",
            value_vars=["race_eodd", "intersectional_eodd"],
            var_name="metric",
            value_name="eodd",
        )
        fig_int_eodd = px.bar(
            melted,
            x="model",
            y="eodd",
            color="metric",
            barmode="group",
            title="Race-Only vs. Intersectional (14-Group) Test EOdd (↓ Lower is Fairer)",
            text_auto=".4f",
        )
        fig_int_eodd.update_layout(xaxis_title="", legend_title="")
        st.plotly_chart(fig_int_eodd, width="stretch")
    with ic2:
        sel_model = st.selectbox(
            "Inspect 7 × 2 Race × Gender Accuracy Heatmap",
            int_sum_df["model"].tolist(),
            index=len(int_sum_df) - 1,
        )
        sub_m = int_sub_df[int_sub_df["model"] == sel_model]
        piv = sub_m.pivot(index="race", columns="gender", values="acc")
        fig_hm = px.imshow(
            piv,
            text_auto=".3f",
            color_continuous_scale="RdYlGn",
            zmin=0.72,
            zmax=0.88,
            title=f"Subgroup Accuracy Heatmap — {sel_model}",
            aspect="auto",
        )
        st.plotly_chart(fig_hm, width="stretch")

# --- Section 7: Uncertainty-Aware Compression ---
if unc_sum_path.exists() and unc_lay_path.exists():
    st.subheader("7. Uncertainty-Aware Compression & Sensitive-Layer Protection")
    st.caption(
        "Profiles layer-wise KL & entropy sensitivity on audit_cal, protects the top 20% most "
        "uncertainty-sensitive Conv2d layers in FP32, and audits selective abstention on the untouched test set."
    )
    unc_sum = pd.read_csv(unc_sum_path)
    unc_lay = pd.read_csv(unc_lay_path)
    st.dataframe(unc_sum, width="stretch")

    uc1, uc2 = st.columns(2)
    with uc1:
        top_layers = unc_lay.head(15)
        fig_lay = px.bar(
            top_layers,
            x="sensitivity_score",
            y="layer",
            color="status",
            orientation="h",
            color_discrete_map={
                "Protected (FP32)": "#2563eb",
                "Quantized (INT8)": "#94a3b8",
            },
            title="Top 15 Most Uncertainty-Sensitive Layers (KL + |ΔEntropy|)",
            labels={"sensitivity_score": "Uncertainty Sensitivity Score", "layer": "Conv2d Layer"},
        )
        fig_lay.update_layout(yaxis=dict(autorange="reversed"), legend_title="")
        st.plotly_chart(fig_lay, width="stretch")
    with uc2:
        if unc_grp_path.exists():
            unc_grp = pd.read_csv(unc_grp_path)
            fig_ugrp = px.bar(
                unc_grp,
                x="group",
                y="flip_rate",
                color="variant",
                barmode="group",
                title="Per-Group Compression Flip Rate: Naive INT8 vs. Uncertainty-Protected",
                labels={"flip_rate": "Prediction Flip Rate vs. FP32 (↓ Better)", "group": ""},
                text_auto=".3f",
            )
            fig_ugrp.update_layout(legend_title="")
            st.plotly_chart(fig_ugrp, width="stretch")

# --- Section 8: Automated Compression Search ---
if search_path.exists():
    st.subheader("8. Automated Compression Search (Pruning × Precision × Distillation)")
    st.caption(
        "Jointly searches structured pruning ratio, quantization precision, distillation weight (alpha_kd), "
        "and dual fairness LR on FairFace E2, then selects the optimal Pareto configuration under live constraints."
    )
    sdf = pd.read_csv(search_path)

    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        s_max_size = st.slider("Search Max Model Size (MB)", 5.0, 60.0, 20.0, 1.0)
    with sc2:
        s_max_eodd = st.slider("Search Max Val EOdd", 0.10, 0.30, 0.20, 0.005)
    with sc3:
        s_min_wga = st.slider("Search Min Val WGA", 0.65, 0.82, 0.72, 0.005)

    feasible = sdf[
        (sdf["est_size_mb"] <= s_max_size)
        & (sdf["val_eodd"] <= s_max_eodd)
        & (sdf["val_wga"] >= s_min_wga)
    ].sort_values("search_score", ascending=False)

    if len(feasible) > 0:
        best = feasible.iloc[0]
        st.success(
            f"**Auto-Selected Winner (Trial #{int(best['trial_id'])}):** "
            f"`prune={int(best['prune_ratio']*100)}%` | `{best['precision']}` | "
            f"`alpha_kd={best['alpha_kd']}` | `dual_lr={best['dual_lr']}` | "
            f"Size **`{best['est_size_mb']} MB`** | Acc **`{best['val_acc']:.4f}`** | "
            f"WGA **`{best['val_wga']:.4f}`** | EOdd **`{best['val_eodd']:.4f}`**"
        )
    else:
        st.warning("No searched configuration meets all three constraints simultaneously. Relax one slider above.")

    sp1, sp2 = st.columns(2)
    with sp1:
        fig_s1 = px.scatter(
            sdf,
            x="est_size_mb",
            y="val_acc",
            color="precision",
            symbol="pareto_optimal",
            symbol_map={True: "star", False: "circle"},
            size="prune_ratio",
            hover_data=["trial_id", "alpha_kd", "dual_lr", "val_wga", "val_eodd", "flip_rate", "search_score"],
            title="Search Landscape: Model Size vs. Validation Accuracy (Stars = Pareto Optimal)",
            labels={"est_size_mb": "Estimated Size (MB, ↓)", "val_acc": "Validation Accuracy (↑)"},
        )
        fig_s1.add_vline(x=s_max_size, line_dash="dash", line_color="#475569")
        st.plotly_chart(fig_s1, width="stretch")
    with sp2:
        fig_s2 = px.scatter(
            sdf,
            x="val_eodd",
            y="val_wga",
            color="precision",
            symbol="pareto_optimal",
            symbol_map={True: "star", False: "circle"},
            hover_data=["trial_id", "prune_ratio", "alpha_kd", "dual_lr", "est_size_mb", "search_score"],
            title="Fairness Search Landscape: Val EOdd vs. Val WGA (Top-Left is Best)",
            labels={"val_eodd": "Validation EOdd Gap (↓ Fairer)", "val_wga": "Validation WGA (↑ Better)"},
        )
        fig_s2.add_vline(x=s_max_eodd, line_dash="dash", line_color="#475569")
        fig_s2.add_hline(y=s_min_wga, line_dash="dash", line_color="#475569")
        st.plotly_chart(fig_s2, width="stretch")

    st.dataframe(sdf, width="stretch")

# --- Section 9: Cross-Device Benchmarking (Intel, NVIDIA, AMD, ARM) ---
if xdev_path.exists():
    st.subheader("9. Cross-Device Benchmarking (Intel, NVIDIA, AMD & ARM)")
    st.caption(
        "Direct hardware measurements on local Intel CPU & NVIDIA RTX 5050 GPU, paired with "
        "FLOP/ISA-anchored Roofline projections for AMD Zen 4 (AVX-512 VNNI) and ARM Cortex-A76 (NEON DotProd). "
        "Running experiments/run_cross_device_bench.py on an AMD or ARM host automatically replaces projections with live measurements."
    )
    xdf = pd.read_csv(xdev_path)

    xf1, xf2 = st.columns([1.2, 2.8])
    with xf1:
        show_proj = st.checkbox("Include Roofline-Projected Devices (AMD, ARM)", value=True)
    xview = xdf if show_proj else xdf[xdf["source"] == "Measured"]
    x_b1 = xview[xview["batch_size"] == 1].copy()

    xc1, xc2 = st.columns(2)
    with xc1:
        fig_xlat = px.bar(
            x_b1,
            x="vendor",
            y="p95_ms",
            color="variant",
            barmode="group",
            pattern_shape="source",
            hover_data=["device", "isa_or_backend", "precision", "size_mb", "throughput_fps"],
            title="Batch-1 p95 Latency Across Hardware Vendors (↓ Lower is Faster)",
            labels={"p95_ms": "p95 Latency (ms)", "vendor": "Hardware Vendor"},
            text_auto=".2f",
        )
        fig_xlat.update_layout(legend_title="")
        st.plotly_chart(fig_xlat, width="stretch")
    with xc2:
        fig_xspd = px.bar(
            x_b1[x_b1["variant"] != "B0 (Teacher FP32)"],
            x="vendor",
            y="speedup_vs_b0",
            color="variant",
            barmode="group",
            pattern_shape="source",
            hover_data=["device", "precision", "p95_ms", "size_mb"],
            title="Measured & Projected Speedup vs. Unpruned Teacher B0 (↑ Higher is Better)",
            labels={"speedup_vs_b0": "Speedup vs. B0 (×)", "vendor": "Hardware Vendor"},
            text_auto=".2f",
        )
        fig_xspd.add_hline(y=1.0, line_dash="dash", line_color="#475569")
        fig_xspd.update_layout(legend_title="")
        st.plotly_chart(fig_xspd, width="stretch")

    st.dataframe(xview, width="stretch")

# --- Section 10: Explainable Compression (Which / Why / Impact) ---
if exp_lay_path.exists() and exp_ch_path.exists() and exp_imp_path.exists():
    st.subheader("10. Explainable Compression: Which Channels, Why & Prediction Impact")
    st.caption(
        "Audits exact channel removals across all 53 ResNet-50 Conv2d layers, highlights minority-critical "
        "channels protected by CVaR-Taylor, and traces prediction changes from B0 -> B1 vs. B0 -> B7a."
    )
    el_df = pd.read_csv(exp_lay_path)
    ec_df = pd.read_csv(exp_ch_path)
    ei_df = pd.read_csv(exp_imp_path)

    em1, em2, em3, em4 = st.columns(4)
    tot_orig = int(el_df["orig_channels"].sum())
    tot_rem = int(el_df["removed_channels"].sum())
    tot_prot = int(el_df["fairness_protected_channels"].sum())
    b7a_flip = float(ei_df[ei_df["model"].str.contains("B7a")]["flip_rate_vs_b0"].mean())
    b1_flip = float(ei_df[ei_df["model"].str.contains("B1")]["flip_rate_vs_b0"].mean())
    em1.metric("Channels Removed", f"{tot_rem:,} / {tot_orig:,} ({100.0 * tot_rem / tot_orig:.1f}%)")
    em2.metric("Fairness-Protected Channels", f"{tot_prot:,}")
    em3.metric("Mean Flip Rate vs B0 (B7a)", f"{b7a_flip * 100:.2f}%", f"{(b7a_flip - b1_flip) * 100:+.2f}% vs B1")
    em4.metric("Pruned Layers", f"{int((el_df['removed_channels'] > 0).sum())} / {len(el_df)}")

    ec1, ec2 = st.columns(2)
    with ec1:
        stage_df = (
            el_df.groupby("stage", as_index=False)[["kept_channels", "removed_channels", "fairness_protected_channels"]]
            .sum()
        )
        stage_melt = stage_df.melt(
            id_vars="stage",
            value_vars=["kept_channels", "removed_channels"],
            var_name="channel_type",
            value_name="count",
        )
        fig_stage = px.bar(
            stage_melt,
            x="stage",
            y="count",
            color="channel_type",
            color_discrete_map={"kept_channels": "#2563eb", "removed_channels": "#ef4444"},
            title="Which Channels Were Removed (ResNet-50 Stage Breakdown)",
            labels={"count": "Output Channels", "stage": "Network Stage"},
            text_auto=True,
        )
        fig_stage.update_layout(legend_title="")
        st.plotly_chart(fig_stage, width="stretch")

    with ec2:
        pruned_layers = el_df[el_df["removed_channels"] > 0]["layer"].tolist()
        sel_layer = st.selectbox("Inspect Channel Decisions for Layer", pruned_layers, index=len(pruned_layers) - 1)
        ch_sub = ec_df[ec_df["layer"] == sel_layer]
        fig_ch = px.scatter(
            ch_sub,
            x="global_taylor",
            y="worst_group_taylor",
            color="status",
            hover_data=["channel_id", "most_sensitive_group", "cvar_taylor", "l2_norm", "reason"],
            color_discrete_map={
                "Removed": "#ef4444",
                "Kept (Core)": "#2563eb",
                "Protected (Fairness)": "#16a34a",
            },
            title=f"Why Channels Were Removed vs. Protected — {sel_layer}",
            labels={
                "global_taylor": "Global Mean Taylor Importance",
                "worst_group_taylor": "Worst-Group Taylor Importance",
            },
        )
        fig_ch.update_layout(legend_title="")
        st.plotly_chart(fig_ch, width="stretch")

    st.markdown("**How Channel Removal Affected Predictions (Untouched Test Set, n = 19,540)**")
    ei1, ei2 = st.columns(2)
    with ei1:
        fig_imp = px.bar(
            ei_df,
            x="group",
            y="flip_rate_vs_b0",
            color="model",
            barmode="group",
            title="Per-Group Prediction Flip Rate vs. Teacher B0 (↓ More Faithful)",
            labels={"flip_rate_vs_b0": "Flip Rate vs. B0", "group": ""},
            text_auto=".3f",
        )
        fig_imp.update_layout(legend_title="")
        st.plotly_chart(fig_imp, width="stretch")
    with ei2:
        fig_reg = px.bar(
            ei_df,
            x="group",
            y="regressions",
            color="model",
            barmode="group",
            title="Per-Group Pruning Regressions (B0 Correct -> Pruned Wrong, ↓ Better)",
            labels={"regressions": "Regression Count", "group": ""},
            text_auto=True,
        )
        fig_reg.update_layout(legend_title="")
        st.plotly_chart(fig_reg, width="stretch")

    if exp_case_path.exists():
        cases_df = pd.read_csv(exp_case_path)
        cat_filter = st.selectbox("Inspect Concrete Prediction Cases", ["All"] + sorted(cases_df["category"].unique().tolist()))
        cview = cases_df if cat_filter == "All" else cases_df[cases_df["category"] == cat_filter]
        st.dataframe(cview, width="stretch")

# --- Section 11: Statistical Fairness Certification (95% Bootstrap CIs & Significance) ---
if cert_sum_path.exists() and cert_pair_path.exists() and cert_sub_path.exists():
    st.subheader("11. Statistical Fairness Certification (1,000-Resample Bootstrap & Hypothesis Tests)")
    st.caption(
        "Stratified non-parametric bootstrap (B = 1,000) on the untouched test set (n = 19,540), paired "
        "difference tests (B7a vs. B1 / B0), and Holm–Bonferroni corrected per-group McNemar tests."
    )
    cs_df = pd.read_csv(cert_sum_path)
    cp_df = pd.read_csv(cert_pair_path)
    csub_df = pd.read_csv(cert_sub_path)

    cc1, cc2 = st.columns(2)
    with cc1:
        cert_eodd_cap = st.slider("Certification Upper-95% CI EOdd Cap", 0.14, 0.22, 0.180, 0.005)
    with cc2:
        cert_acc_tol = st.slider("Accuracy Non-Inferiority Margin vs. B0", 0.005, 0.030, 0.010, 0.002)

    b0_acc_pt = float(cs_df.loc[cs_df["model"].str.contains("B0"), "acc"].values[0])
    cs_live = cs_df.copy()
    cs_live["live_cert"] = cs_live.apply(
        lambda r: "CERTIFIED"
        if (r["eodd_ci_hi"] <= cert_eodd_cap and r["acc_ci_lo"] >= (b0_acc_pt - cert_acc_tol))
        else "NOT CERTIFIED",
        axis=1,
    )

    b7_row = cs_live[cs_live["model"].str.contains("B7a")].iloc[0]
    b1_row = cs_live[cs_live["model"].str.contains("B1")].iloc[0]
    cm1, cm2, cm3, cm4 = st.columns(4)
    cm1.metric("B7a Certification", b7_row["live_cert"])
    cm2.metric("B1 Certification", b1_row["live_cert"])
    cm3.metric("B7a Test EOdd (95% CI)", f"{b7_row['eodd']:.4f}", f"[{b7_row['eodd_ci_lo']:.4f}, {b7_row['eodd_ci_hi']:.4f}]")
    cm4.metric("B7a Test WGA (95% CI)", f"{b7_row['wga']:.4f}", f"[{b7_row['wga_ci_lo']:.4f}, {b7_row['wga_ci_hi']:.4f}]")

    cg1, cg2 = st.columns(2)
    with cg1:
        cs_plot = cs_live.copy()
        cs_plot["err_plus"] = cs_plot["eodd_ci_hi"] - cs_plot["eodd"]
        cs_plot["err_minus"] = cs_plot["eodd"] - cs_plot["eodd_ci_lo"]
        fig_ci = px.scatter(
            cs_plot,
            x="model",
            y="eodd",
            color="live_cert",
            error_y="err_plus",
            error_y_minus="err_minus",
            color_discrete_map={"CERTIFIED": "#16a34a", "NOT CERTIFIED": "#dc2626"},
            title="Test EOdd with 95% Bootstrap Confidence Intervals (↓ Fairer)",
            labels={"eodd": "Test EOdd Gap (95% CI)", "model": ""},
        )
        fig_ci.update_traces(marker=dict(size=12))
        fig_ci.add_hline(y=cert_eodd_cap, line_dash="dash", line_color="#475569", annotation_text="Certification Cap")
        fig_ci.update_layout(legend_title="")
        st.plotly_chart(fig_ci, width="stretch")

    with cg2:
        sub_cmp = csub_df[csub_df["model"].isin(["B1 (Conventional Pruned)", "B7a (FairHybrid Pruned)"])].copy()
        sub_cmp["err_plus"] = sub_cmp["acc_ci_hi"] - sub_cmp["acc"]
        sub_cmp["err_minus"] = sub_cmp["acc"] - sub_cmp["acc_ci_lo"]
        fig_sci = px.bar(
            sub_cmp,
            x="group",
            y="acc",
            color="model",
            barmode="group",
            error_y="err_plus",
            error_y_minus="err_minus",
            title="Per-Subgroup Accuracy with 95% Bootstrap CIs (B1 vs. B7a)",
            labels={"acc": "Subgroup Accuracy (95% CI)", "group": ""},
        )
        fig_sci.update_yaxes(range=[0.74, 0.87])
        fig_sci.update_layout(legend_title="")
        st.plotly_chart(fig_sci, width="stretch")

    st.markdown("**Paired Bootstrap Hypothesis Tests (Identical Test Resamples, B = 1,000)**")
    st.dataframe(cp_df, width="stretch")

    st.markdown("**Subgroup 95% CIs & Holm–Bonferroni Corrected McNemar Tests (B7a vs. B1)**")
    st.dataframe(csub_df[csub_df["model"].str.contains("B7a")], width="stretch")

# --- Section 12: Energy-Aware Compression (Performance per Watt) ---
if energy_path.exists():
    st.subheader("12. Energy-Aware Compression (Watts, mJ/Image & Performance per Watt)")
    st.caption(
        "Live NVIDIA RTX 5050 power sampling via nvidia-smi + Intel CPU active power profiling, "
        "quantifying Joules per 1,000 images, FPS/Watt, and Fairness-per-Watt."
    )
    edf = pd.read_csv(energy_path)
    ec1, ec2 = st.columns(2)
    with ec1:
        fig_ej = px.bar(
            edf,
            x="variant",
            y="energy_mj_per_img",
            color="device",
            barmode="group",
            hover_data=["precision", "batch_size", "avg_power_w", "throughput_fps", "power_source"],
            title="Energy Consumption per Image (mJ/img, ↓ Lower is Greener)",
            labels={"energy_mj_per_img": "Energy (mJ / image)", "variant": ""},
            text_auto=".1f",
        )
        fig_ej.update_layout(legend_title="")
        st.plotly_chart(fig_ej, width="stretch")
    with ec2:
        fig_fpw = px.bar(
            edf,
            x="variant",
            y="fps_per_watt",
            color="device",
            barmode="group",
            hover_data=["avg_power_w", "fairness_per_watt", "power_source"],
            title="Performance per Watt (FPS / Watt, ↑ Higher is More Efficient)",
            labels={"fps_per_watt": "FPS / Watt", "variant": ""},
            text_auto=".2f",
        )
        fig_fpw.update_layout(legend_title="")
        st.plotly_chart(fig_fpw, width="stretch")
    st.dataframe(edf, width="stretch")

# --- Section 13: Continual Fairness Monitoring ---
if monitor_path.exists():
    st.subheader("13. Continual Fairness Monitoring (Streaming Distribution Shift Detection)")
    st.caption(
        "Tracks EOdd, WGA, CUSUM fairness drift, and probability PSI across 6 incoming data windows "
        "(IID → Minority Surge → Low-Light → Sensor Noise → Compound → Severe Shift)."
    )
    mdf = pd.read_csv(monitor_path)
    mc1, mc2 = st.columns(2)
    with mc1:
        fig_meo = px.line(
            mdf,
            x="window",
            y="eodd",
            color="model",
            markers=True,
            hover_data=["scenario_label", "acc", "wga", "cusum_eodd", "alert_status"],
            title="Streaming Fairness Trajectory: EOdd Across Shift Windows (↓ Fairer)",
            labels={"eodd": "Window EOdd Gap", "window": "Incoming Stream Window"},
        )
        fig_meo.add_hline(y=0.185, line_dash="dot", line_color="#f59e0b", annotation_text="WATCH")
        fig_meo.add_hline(y=0.220, line_dash="dash", line_color="#dc2626", annotation_text="DRIFT ALERT")
        st.plotly_chart(fig_meo, width="stretch")
    with mc2:
        fig_mcus = px.line(
            mdf,
            x="window",
            y="cusum_eodd",
            color="model",
            markers=True,
            hover_data=["scenario_label", "prob_psi", "alert_status"],
            title="CUSUM Fairness Deterioration Detector (↑ Triggers Recalibration)",
            labels={"cusum_eodd": "Cumulative EOdd Drift (CUSUM)", "window": "Incoming Stream Window"},
        )
        fig_mcus.add_hline(y=0.05, line_dash="dash", line_color="#dc2626", annotation_text="Alert Threshold (0.05)")
        st.plotly_chart(fig_mcus, width="stretch")
    st.dataframe(mdf, width="stretch")

# --- Section 14: Multi-Objective Auto Optimiser (5 Objectives Live TOPSIS) ---
if mo_cand_path.exists():
    st.subheader("14. Multi-Objective Auto Optimiser (Accuracy × Fairness × Latency × Memory × Energy)")
    st.caption(
        "Adjust the 5 objective weights live—our TOPSIS engine re-ranks the 5D Pareto frontier "
        "in real time to pick the best compressed model for your exact deployment budget."
    )
    moc = pd.read_csv(mo_cand_path)

    w1, w2, w3, w4, w5 = st.columns(5)
    with w1:
        wa = st.slider("Accuracy Weight", 0.0, 1.0, 0.25, 0.05)
    with w2:
        wf = st.slider("Fairness Weight", 0.0, 1.0, 0.25, 0.05)
    with w3:
        wl = st.slider("Latency Weight", 0.0, 1.0, 0.20, 0.05)
    with w4:
        wm = st.slider("Memory Weight", 0.0, 1.0, 0.15, 0.05)
    with w5:
        we = st.slider("Energy Weight", 0.0, 1.0, 0.15, 0.05)

    cols_5 = ["accuracy", "fairness_eodd", "latency_ms", "memory_mb", "energy_mj"]
    max_flags = [True, False, False, False, False]
    mat = moc[cols_5].to_numpy(dtype=np.float64)
    norm = np.zeros_like(mat)
    for k in range(5):
        lo, hi = mat[:, k].min(), mat[:, k].max()
        span = hi - lo if hi > lo else 1.0
        norm[:, k] = (mat[:, k] - lo) / span if max_flags[k] else (hi - mat[:, k]) / span
    wvec = np.array([wa, wf, wl, wm, we], dtype=np.float64)
    wvec = wvec / max(1e-9, wvec.sum())
    wmat = norm * wvec
    d_best = np.linalg.norm(wmat - wmat.max(axis=0), axis=1)
    d_worst = np.linalg.norm(wmat - wmat.min(axis=0), axis=1)
    moc_live = moc.copy()
    moc_live["live_topsis_score"] = np.round(d_worst / np.clip(d_best + d_worst, 1e-12, None), 4)
    moc_live = moc_live.sort_values("live_topsis_score", ascending=False).reset_index(drop=True)

    win = moc_live.iloc[0]
    st.success(
        f"**5-Objective Winner:** `{win['candidate']}` (TOPSIS **`{win['live_topsis_score']:.4f}`**, "
        f"5D Pareto: `{win['pareto_5d']}`) — Acc **`{win['accuracy']:.4f}`** | EOdd **`{win['fairness_eodd']:.4f}`** | "
        f"Latency **`{win['latency_ms']} ms`** | Memory **`{win['memory_mb']} MB`** | Energy **`{win['energy_mj']} mJ/img`**"
    )

    fig_par = px.parallel_coordinates(
        moc_live,
        dimensions=["accuracy", "fairness_eodd", "latency_ms", "memory_mb", "energy_mj"],
        color="live_topsis_score",
        color_continuous_scale="Viridis",
        title="5-Objective Trade-Off Landscape (Parallel Coordinates — Brighter = Higher TOPSIS Score)",
    )
    st.plotly_chart(fig_par, width="stretch")

    if mo_prof_path.exists():
        st.markdown("**Pre-Computed Deployment Personas**")
        st.dataframe(pd.read_csv(mo_prof_path), width="stretch")
    st.dataframe(moc_live, width="stretch")

st.divider()

# --- Section 15: Automatic Multi-Hardware Optimisation ---
st.header("15. Automatic Multi-Hardware Optimisation")
st.caption(
    "Select any of the 6 deployment hardware classes to search for the optimal pruning & quantization "
    "configuration. Intel CPU & NVIDIA RTX 5050 use measured local benchmarks; AMD, ARM, Mobile, and "
    "Edge AI use transparently labeled ISA-anchored Roofline projections."
)

mhw_c1, mhw_c2, mhw_c3, mhw_c4 = st.columns([1.8, 1.3, 1.0, 1.0])
with mhw_c1:
    sel_hw = st.selectbox(
        "Deployment Hardware Target",
        list(HARDWARE_TARGETS.keys()),
        format_func=lambda k: HARDWARE_TARGETS[k].display_name,
        key="mhw_target_select",
    )
with mhw_c2:
    sel_prio = st.selectbox(
        "Optimization Priority",
        list(PRIORITY_WEIGHTS.keys()),
        key="mhw_priority_select",
    )
with mhw_c3:
    spec_sel = HARDWARE_TARGETS[sel_hw]
    mhw_max_size = st.number_input(
        "Max Size (MB, 0=none)",
        min_value=0.0,
        max_value=120.0,
        value=float(spec_sel.default_size_budget_mb),
        step=2.0,
        key=f"mhw_max_size_{sel_hw}",
    )
with mhw_c4:
    mhw_max_lat = st.number_input(
        "Max Latency (ms, 0=none)",
        min_value=0.0,
        max_value=100.0,
        value=float(spec_sel.default_latency_budget_ms),
        step=1.0,
        key=f"mhw_max_lat_{sel_hw}",
    )

mhw_gpu_mode = "batch1"
if sel_hw == "NVIDIA GPU":
    mhw_gpu_mode = st.radio(
        "RTX 5050 Serving Mode",
        ["batch1", "batch32"],
        format_func=lambda x: "Batch=1 Interactive (Kernel-Launch Bound)" if x == "batch1" else "Batch=32 High Throughput (Tensor Cores)",
        horizontal=True,
        key="mhw_gpu_mode",
    )

mhw_ranked, mhw_win, mhw_ok = optimize_for_hardware(
    hw_key=sel_hw,
    priority=sel_prio,
    max_size_mb=(mhw_max_size if mhw_max_size > 0 else None),
    max_latency_ms=(mhw_max_lat if mhw_max_lat > 0 else None),
    gpu_batch_mode=mhw_gpu_mode,
)

if mhw_ok:
    st.success(
        f"**Optimal for {sel_hw} ({spec_sel.measurement_tag}):** `{mhw_win['method']}` | "
        f"Score **`{mhw_win['hw_score_100']}/100`** | Size **`{mhw_win['size_mb']} MB`** | "
        f"Latency **`{mhw_win['latency_ms']} ms`** (`{mhw_win['speedup_vs_b0']}x` vs B0) | "
        f"Acc **`{mhw_win['test_acc']*100:.2f}%`** | EOdd **`{mhw_win['test_eodd']:.4f}`**"
    )
else:
    st.warning(
        f"No configuration met both hard caps on {sel_hw}. Showing highest-scoring fallback: "
        f"`{mhw_win['method']}` (`{mhw_win['size_mb']} MB`, `{mhw_win['latency_ms']} ms`)."
    )

st.info(f"**Why {sel_hw} favors this configuration ({spec_sel.isa_summary}):** {spec_sel.why_hardware_behaves_this_way}")

mhw_left, mhw_right = st.columns(2)
with mhw_left:
    fig_mhw = px.bar(
        mhw_ranked,
        x="short_name",
        y="latency_ms",
        color="meets_constraints",
        color_discrete_map={True: "#16a34a", False: "#94a3b8"},
        hover_data=["precision", "size_mb", "test_acc", "test_eodd", "energy_mj_per_img", "data_source"],
        title=f"Candidate Latency on {sel_hw} (↓ Lower is Faster, Green = Meets Caps)",
        labels={"latency_ms": "Latency (ms/img)", "short_name": ""},
        text_auto=".2f",
    )
    if mhw_max_lat > 0:
        fig_mhw.add_hline(y=mhw_max_lat, line_dash="dash", line_color="#dc2626", annotation_text="Latency Budget")
    fig_mhw.update_layout(legend_title="Feasible")
    st.plotly_chart(fig_mhw, width="stretch")
with mhw_right:
    all_hw_df = build_all_hardware_summary()
    flip_melt = all_hw_df[["hardware", "isa", "b7a_fp32_ms", "b7a_int8_ms"]].melt(
        id_vars=["hardware", "isa"],
        value_vars=["b7a_fp32_ms", "b7a_int8_ms"],
        var_name="variant",
        value_name="compare_latency_ms",
    )
    flip_melt["variant"] = flip_melt["variant"].map(
        {"b7a_fp32_ms": "B7a Pruned FP32", "b7a_int8_ms": "B7a Static QDQ INT8"}
    )
    fig_flip = px.bar(
        flip_melt,
        x="hardware",
        y="compare_latency_ms",
        color="variant",
        barmode="group",
        hover_data=["isa"],
        title="Same Model, Different Hardware: When INT8 Becomes Slower vs. Faster",
        labels={"compare_latency_ms": "Batch-1 Latency (ms, ↓ Faster)", "hardware": ""},
        text_auto=".2f",
    )
    fig_flip.update_layout(legend_title="")
    st.plotly_chart(fig_flip, width="stretch")
with st.expander("View All 6 Hardware Winners & Full Ranked Table", expanded=False):
    st.dataframe(all_hw_df, width="stretch")
    st.dataframe(
        mhw_ranked[
            [
                "short_name",
                "precision",
                "size_mb",
                "latency_ms",
                "throughput_fps",
                "speedup_vs_b0",
                "test_acc",
                "test_eodd",
                "energy_mj_per_img",
                "hw_score_100",
                "meets_constraints",
                "data_source",
            ]
        ],
        width="stretch",
    )

st.divider()

# --- Section 16: Compression Battle Arena (Radar Charts & Score Tables) ---
st.header("16. Compression Battle Arena")
st.caption(
    "Head-to-head evaluation across your verified FairFace E2 models (n = 19,540 untouched test set) "
    "using a 7-axis normalized Radar Chart, weighted Score Table, and 1v1 Duel inspector. "
    f"Latency & energy automatically reflect **{sel_hw}** selected above."
)

ba_c1, ba_c2, ba_c3 = st.columns([2.2, 1.2, 1.0])
with ba_c1:
    arena_radar_scale = st.radio(
        "Radar Axis Scaling",
        ["Scaled Arena (25–100, clearer trade-offs)", "Strict Min-Max (0–100)"],
        horizontal=True,
        key="arena_scale",
    )
with ba_c2:
    arena_inc_14g = st.checkbox("Include B7a-14G Intersectional", value=True, key="arena_inc_14g")
with ba_c3:
    arena_preset = st.selectbox(
        "Arena Scoring Profile",
        ["Balanced", "Fairness First", "Edge Mobile", "Speed First"],
        key="arena_preset",
    )

arena_weight_map = {
    "Balanced": {"accuracy": 0.18, "fairness": 0.20, "wga": 0.12, "size": 0.15, "speed": 0.15, "energy": 0.10, "stability": 0.10},
    "Fairness First": {"accuracy": 0.18, "fairness": 0.32, "wga": 0.20, "size": 0.08, "speed": 0.07, "energy": 0.05, "stability": 0.10},
    "Edge Mobile": {"accuracy": 0.14, "fairness": 0.14, "wga": 0.10, "size": 0.26, "speed": 0.16, "energy": 0.14, "stability": 0.06},
    "Speed First": {"accuracy": 0.15, "fairness": 0.12, "wga": 0.08, "size": 0.10, "speed": 0.35, "energy": 0.12, "stability": 0.08},
}

arena_df = compute_arena_scores(
    hw_key=sel_hw,
    gpu_batch_mode=mhw_gpu_mode,
    weights=arena_weight_map[arena_preset],
    radar_floor=(25.0 if arena_radar_scale.startswith("Scaled") else 0.0),
    include_intersectional=arena_inc_14g,
)

all_fighters = arena_df["short_name"].tolist()
default_selected = all_fighters[:4] if len(all_fighters) >= 4 else all_fighters
chosen_fighters = st.multiselect(
    "Select Configurations to Overlay on Radar Chart",
    all_fighters,
    default=default_selected,
    key="arena_fighters_ms",
)

ba_left, ba_right = st.columns([1.25, 1.0])
with ba_left:
    radar_axes = ["Accuracy", "Fairness (EOdd)", "Worst-Group (WGA)", "Size Compactness", "Speed", "Energy", "Stability"]
    radar_cols = ["score_accuracy", "score_fairness", "score_wga", "score_size", "score_speed", "score_energy", "score_stability"]

    fig_radar = go.Figure()
    for _, r in arena_df[arena_df["short_name"].isin(chosen_fighters)].iterrows():
        vals = [float(r[col]) for col in radar_cols]
        fig_radar.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=radar_axes + [radar_axes[0]],
                fill="toself",
                opacity=0.65,
                name=f"#{int(r['rank'])} {r['short_name']} ({r['overall_score']:.1f})",
            )
        )
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title=f"7-Axis Compression Radar — {sel_hw} ({arena_preset})",
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        height=470,
    )
    st.plotly_chart(fig_radar, width="stretch")

with ba_right:
    fig_ascore = px.bar(
        arena_df.sort_values("overall_score", ascending=True),
        x="overall_score",
        y="short_name",
        color="overall_score",
        color_continuous_scale="Tealgrn",
        orientation="h",
        title=f"Arena Leaderboard Score (0–100, {arena_preset})",
        labels={"overall_score": "Overall Arena Score", "short_name": ""},
        text_auto=".1f",
    )
    fig_ascore.update_layout(coloraxis_showscale=False, height=470)
    st.plotly_chart(fig_ascore, width="stretch")

st.markdown("**Battle Arena Score Table (Exact Verified Metrics + 0–100 Sub-Scores)**")
display_cols = [
    "rank",
    "short_name",
    "precision",
    "test_acc",
    "test_wga",
    "test_eodd",
    "size_mb",
    "latency_ms",
    "energy_mj_per_img",
    "flip_rate_pct",
    "overall_score",
    "data_source",
]
st.dataframe(
    arena_df[display_cols].rename(
        columns={
            "rank": "Rank",
            "short_name": "Method",
            "precision": "Precision",
            "test_acc": "Accuracy",
            "test_wga": "WGA",
            "test_eodd": "EOdd (↓)",
            "size_mb": "Size (MB)",
            "latency_ms": f"Latency ms ({sel_hw})",
            "energy_mj_per_img": "Energy (mJ/img)",
            "flip_rate_pct": "Flip vs FP32 (%)",
            "overall_score": "Arena Score",
            "data_source": "Source",
        }
    ),
    width="stretch",
    hide_index=True,
)

# 1v1 Head-to-Head Duel
st.markdown("**Head-to-Head Duel (Pick Any Two Methods)**")
d_c1, d_c2 = st.columns(2)
with d_c1:
    f_a_name = st.selectbox("Fighter A (Contender)", all_fighters, index=0, key="arena_duel_a")
with d_c2:
    f_b_idx = min(len(all_fighters) - 1, all_fighters.index("Original (B0)") if "Original (B0)" in all_fighters else 1)
    f_b_name = st.selectbox("Fighter B (Baseline)", all_fighters, index=f_b_idx, key="arena_duel_b")

ra = arena_df[arena_df["short_name"] == f_a_name].iloc[0]
rb = arena_df[arena_df["short_name"] == f_b_name].iloc[0]
dm1, dm2, dm3, dm4, dm5 = st.columns(5)
dm1.metric("Accuracy", f"{ra['test_acc']*100:.2f}%", f"{(ra['test_acc']-rb['test_acc'])*100:+.2f} pp")
dm2.metric("EOdd (↓ Fairer)", f"{ra['test_eodd']:.4f}", f"{ra['test_eodd']-rb['test_eodd']:+.4f}", delta_color="inverse")
dm3.metric("Model Size", f"{ra['size_mb']:.2f} MB", f"{ra['size_mb']-rb['size_mb']:+.2f} MB", delta_color="inverse")
dm4.metric(f"Latency ({sel_hw})", f"{ra['latency_ms']:.2f} ms", f"{ra['latency_ms']-rb['latency_ms']:+.2f} ms", delta_color="inverse")
dm5.metric("Energy", f"{ra['energy_mj_per_img']:.1f} mJ", f"{ra['energy_mj_per_img']-rb['energy_mj_per_img']:+.1f} mJ", delta_color="inverse")

# Champion Selection & Deployment Export
st.markdown("**Select Winning Configuration for Deployment**")
sel_col1, sel_col2 = st.columns([2, 1])
with sel_col1:
    picked_name = st.selectbox("Lock-In Deployment Configuration", all_fighters, index=0, key="arena_pick_final")
with sel_col2:
    st.write("")
    st.write("")
    lock_btn = st.button("Select & Save Champion", type="primary", key="arena_lock_btn")

picked_row = arena_df[arena_df["short_name"] == picked_name].iloc[0]
if lock_btn:
    champ_data = save_selected_champion(picked_row, sel_hw)
    st.success(f"Saved **{champ_data['method']}** for **{sel_hw}** to `results/arena_selected_champion.json`.")

st.code(f"# Selected Artifact: {picked_row['artifact_path']}\n{picked_row['cli_command']}", language="bash")
picked_art = Path(str(picked_row["artifact_path"]))
if picked_art.exists() and picked_art.suffix in (".onnx", ".pt"):
    st.download_button(
        f"Download Selected Model ({picked_art.name})",
        picked_art.read_bytes(),
        file_name=picked_art.name,
        key="arena_dl_selected",
    )

st.divider()
# --- Section 17: Fairness Guardian (Demographic Fairness OR Task Quality & Robustness) ---
st.divider()
st.header("17. Fairness Guardian — Before vs. After Compression Safety Gate")
st.caption(
    "Automatically audits Overall Accuracy, Worst-Group Accuracy, Equalized Odds, Equal Opportunity, "
    "14-group Intersectional performance, and 95% Confidence Intervals before vs. after compression—or "
    "switches to task-specific quality & robustness checks for non-demographic models (YOLO, BERT, ViT, Custom)."
)

fg_c1, fg_c2 = st.columns([1.6, 1.8])
with fg_c1:
    fg_mode = st.selectbox(
        "Audit Domain Mode",
        [
            "Demographic Fairness Audit (FairFace E2)",
            "Non-Demographic Task Quality & Robustness (Universal Model)",
        ],
        key="fg_domain_mode",
    )

if fg_mode.startswith("Demographic"):
    with fg_c2:
        fg_cand = st.selectbox(
            "Compressed Model to Inspect (vs. Teacher B0)",
            list(DEMOGRAPHIC_MODELS.keys()),
            index=0,
            key="fg_demo_candidate",
        )

    with st.expander("Adjust Guardian Safety Thresholds", expanded=False):
        ft1, ft2, ft3, ft4 = st.columns(4)
        with ft1:
            fg_max_acc_drop = st.slider("Max Acc Drop (pp)", 0.5, 5.0, 1.5, 0.1, key="fg_acc_drop") / 100.0
        with ft2:
            fg_max_wga_drop = st.slider("Max WGA Drop (pp)", 0.5, 5.0, 1.2, 0.1, key="fg_wga_drop") / 100.0
        with ft3:
            fg_max_eodd_inc = st.slider("Max EOdd Increase", 0.005, 0.050, 0.015, 0.002, key="fg_eodd_inc")
        with ft4:
            fg_max_flip = st.slider("Max INT8 Flip Rate (%)", 0.5, 5.0, 1.5, 0.1, key="fg_flip_pct")

    fg_rep = evaluate_demographic_guardian(
        candidate_label=fg_cand,
        max_acc_drop=fg_max_acc_drop,
        max_wga_drop=fg_max_wga_drop,
        max_eodd_increase=fg_max_eodd_inc,
        max_flip_pct=fg_max_flip,
    )

    if fg_rep["severity"] == "PASS":
        st.success(f"**FAIRNESS GUARDIAN VERDICT: PASS** — `{fg_rep['candidate']}` clears all subgroup fairness gates vs. `{fg_rep['baseline']}`.")
    elif fg_rep["severity"] == "WARNING":
        st.warning(f"**FAIRNESS GUARDIAN VERDICT: WARNING** — `{fg_rep['candidate']}` shows moderate subgroup/stability degradation vs. `{fg_rep['baseline']}`.")
    else:
        st.error(f"**FAIRNESS GUARDIAN VERDICT: ALERT (Significant Subgroup Damage)** — `{fg_rep['candidate']}` breached fairness safety thresholds vs. `{fg_rep['baseline']}`.")

    for w_msg in fg_rep["warnings"]:
        st.warning(w_msg)

    if fg_rep["severity"] != "PASS":
        st.info(
            f"**Recommended Safer Alternative:** `{fg_rep['recommended_config']}`\n\n"
            f"**Why:** {fg_rep['recommended_reason']}"
        )
    else:
        st.caption(fg_rep["recommended_reason"])

    st.markdown("**Before vs. After Compression — Fairness & Confidence Intervals (Untouched Test Set, n = 19,540)**")
    st.dataframe(fg_rep["metrics_table"], width="stretch", hide_index=True)

    if fg_rep["paired_notes"]:
        st.caption(" | ".join(fg_rep["paired_notes"]))

    fg_l, fg_r = st.columns(2)
    with fg_l:
        if len(fg_rep["subgroup_table"]) > 0:
            sub_t = fg_rep["subgroup_table"]
            fig_fg_sub = px.bar(
                sub_t,
                x="Subgroup",
                y="Acc Delta",
                color="Flag",
                color_discrete_map={"OK": "#16a34a", "WATCH": "#f59e0b", "HARM": "#dc2626"},
                hover_data=["Before Acc (B0)", "After Acc", "After Acc 95% CI"],
                title=f"Subgroup Accuracy Shift vs. Teacher B0 — {fg_cand}",
                labels={"Acc Delta": "Δ Accuracy (After − Before)", "Subgroup": ""},
                text_auto=".4f",
            )
            fig_fg_sub.add_hline(y=0.0, line_color="#475569")
            fig_fg_sub.add_hline(y=-0.015, line_dash="dash", line_color="#dc2626", annotation_text="Harm Threshold")
            st.plotly_chart(fig_fg_sub, width="stretch")
        else:
            st.info("Per-subgroup breakdown table is available for B1 and B7a FP32 (from bootstrap & explainability CSVs).")

    with fg_r:
        if len(fg_rep["intersectional_delta_table"]) > 0:
            idf = fg_rep["intersectional_delta_table"]
            piv_d = idf.pivot(index="race", columns="gender", values="acc_delta")
            fig_fg_hm = px.imshow(
                piv_d,
                text_auto="+.3f",
                color_continuous_scale="RdYlGn",
                zmin=-0.03,
                zmax=0.03,
                title=f"FairVis Intersectional Shift (After − B0) — {fg_cand}",
                aspect="auto",
            )
            st.plotly_chart(fig_fg_hm, width="stretch")
        else:
            st.info("Run experiments/run_intersectional_e2.py to enable the 14-group Race × Gender delta heatmap.")

    if len(fg_rep["subgroup_table"]) > 0:
        with st.expander("View Full Subgroup Table with 95% Confidence Intervals", expanded=False):
            st.dataframe(fg_rep["subgroup_table"], width="stretch", hide_index=True)

    fg_json = save_guardian_report(fg_rep, Path("results/fairness_guardian_report.json"))
    st.download_button(
        "Download Fairness Guardian Report (JSON)",
        fg_json.read_bytes(),
        file_name="fairness_guardian_report.json",
        key="fg_dl_demo_json",
    )

else:
    with fg_c2:
        ft_c1, ft_c2, ft_c3 = st.columns(3)
        with ft_c1:
            fg_min_cos = st.slider("Min Cosine Sim", 0.50, 0.99, 0.90, 0.01, key="fg_min_cos")
        with ft_c2:
            fg_min_top1 = st.slider("Min Top-1 (%)", 50.0, 100.0, 85.0, 1.0, key="fg_min_top1")
        with ft_c3:
            fg_max_mae = st.slider("Max Logit MAE", 0.05, 1.50, 0.25, 0.05, key="fg_max_mae")

    fg_rep = evaluate_task_quality_guardian(
        min_cosine=fg_min_cos,
        min_top1_pct=fg_min_top1,
        max_mae=fg_max_mae,
    )
    st.info(f"**Task-Adaptive Mode Active ({fg_rep['task_domain']}):** {fg_rep['replaced_reason']}")
    if fg_rep["severity"] == "PASS":
        st.success(f"**QUALITY & ROBUSTNESS GUARDIAN: PASS** — `{fg_rep.get('model_name', 'Model')}` clears task-specific thresholds.")
    elif fg_rep["severity"] == "WARNING":
        st.warning("**QUALITY & ROBUSTNESS GUARDIAN: WARNING** — Review drift/efficiency warnings below.")
    else:
        st.error("**QUALITY & ROBUSTNESS GUARDIAN: ALERT** — Compression degraded task quality significantly.")

    for w_msg in fg_rep["warnings"]:
        st.warning(w_msg)

    if len(fg_rep["checks_table"]) > 0:
        st.dataframe(fg_rep["checks_table"], width="stretch", hide_index=True)

    st.info(
        f"**Recommended Configuration:** `{fg_rep['recommended_config']}`\n\n"
        f"**Why:** {fg_rep['recommended_reason']}"
    )
    if fg_rep.get("note_weights"):
        st.caption(fg_rep["note_weights"])

    if fg_rep.get("artifact_path") and Path(fg_rep["artifact_path"]).exists():
        if st.button("Run Live Input-Perturbation Robustness Probe (via WSL)", key="fg_btn_probe"):
            with st.spinner("Running perturbation robustness probe on compressed model..."):
                cmd_args = [
                    "--mode", "probe",
                    "--model-path", fg_rep["artifact_path"].replace("\\", "/"),
                    "--model-tag", fg_rep.get("model_tag", "custom"),
                ]
                try:
                    from src.evaluation.fairness_guardian import run_live_robustness_probe

                    pr_out = run_live_robustness_probe(fg_rep["artifact_path"], fg_rep.get("model_tag", "custom"))
                    st.success(f"Probe complete: {pr_out}")
                except Exception as native_exc:
                    ok, msg = _run_wsl_fallback("src/evaluation/fairness_guardian.py", cmd_args, native_exc)
                    if ok:
                        st.success("Robustness probe complete! Re-run/refresh to view the perturbation row.")
                    else:
                        st.error(msg)

    fg_json = save_guardian_report(fg_rep, Path("results/fairness_guardian_report.json"))
    st.download_button(
        "Download Task Quality & Robustness Report (JSON)",
        fg_json.read_bytes(),
        file_name="fairness_guardian_report.json",
        key="fg_dl_task_json",
    )

# --- Section 18: One-Click Model Deployment ---
st.divider()
st.header("18. One-Click Model Deployment")
st.caption(
    "Package any compressed model for ONNX Runtime, PyTorch, TensorFlow Lite, OpenVINO, or NVIDIA TensorRT "
    "with its configuration JSON, benchmark & fairness report, inference script, and step-by-step README."
)

avail_rt = detect_available_runtimes()
rt_cols = st.columns(5)
for idx, (rt_name, is_avail) in enumerate(avail_rt.items()):
    rt_cols[idx].metric(
        rt_name,
        "Installed" if is_avail else "Script Pack",
        "Direct export/run" if is_avail else "Convert on target",
        delta_color="normal" if is_avail else "off",
    )

dep_catalog = load_catalog_with_universal()
dep_c1, dep_c2, dep_c3 = st.columns([2.2, 1.4, 1.0])
with dep_c1:
    dep_model_label = st.selectbox(
        "Select Compressed Model to Export",
        list(dep_catalog.keys()),
        index=0,
        key="dep_model_select",
    )
with dep_c2:
    dep_target = st.selectbox(
        "Target Deployment Runtime",
        list(DEPLOYMENT_TARGETS.keys()),
        index=0,
        key="dep_target_select",
    )
with dep_c3:
    dep_auto_onnx = st.checkbox(
        "Auto-build missing .onnx (WSL)",
        value=False,
        help="Runs torch.onnx.export in WSL Ubuntu-24.04 if only a .pt file exists locally.",
        key="dep_auto_onnx",
    )

if st.button("Generate One-Click Deployment Bundle (ZIP)", type="primary", key="dep_btn_export"):
    with st.spinner(f"Packaging {dep_model_label} for {dep_target}..."):
        meta_sel = dep_catalog[dep_model_label]
        if dep_auto_onnx and dep_target != "PyTorch":
            onnx_target_p = Path(meta_sel["onnx_path"])
            pt_src_p = Path(meta_sel["pt_path"])
            if not onnx_target_p.exists() and pt_src_p.exists():
                shape_arg = ",".join(str(d) for d in meta_sel["input_shape"])
                conv_args = [
                    "--pt-path", str(pt_src_p).replace("\\", "/"),
                    "--onnx-path", str(onnx_target_p).replace("\\", "/"),
                    "--input-shape", shape_arg,
                    "--modality", meta_sel["modality"],
                ]
                ok_c, msg_c = _run_wsl_fallback("src/deployment/pt_to_onnx.py", conv_args, RuntimeError("PyTorch export requires WSL"))
                if not ok_c:
                    st.warning(f"Could not auto-convert .pt -> .onnx ({msg_c}); packaging source .pt + conversion script instead.")

        bundle = build_deployment_bundle(dep_model_label, dep_target)
        st.session_state["last_dep_bundle"] = bundle

bundle_res = st.session_state.get("last_dep_bundle")
if bundle_res and Path(bundle_res["zip_path"]).exists():
    zp = Path(bundle_res["zip_path"])
    st.success(
        f"**Bundle Ready:** `{zp.name}` (**{bundle_res['zip_size_mb']} MB**) — "
        f"Status: `{bundle_res['bundle_status']}`"
    )
    st.download_button(
        f"Download Deployment Package ({zp.name} — {bundle_res['zip_size_mb']} MB)",
        zp.read_bytes(),
        file_name=zp.name,
        mime="application/zip",
        type="primary",
        key="dep_dl_zip",
    )

    b_l, b_r = st.columns([1.0, 1.3])
    with b_l:
        st.markdown("**Included Bundle Files**")
        for fname in bundle_res["included_files"]:
            st.write(f"- `{fname}`")
        st.markdown("**Deployment Configuration (`deploy_config.json`)**")
        st.json(bundle_res["config"])
    with b_r:
        st.markdown("**Deployment Instructions (`README_DEPLOY.md`)**")
        st.markdown(bundle_res["readme_md"])
        st.markdown("**Benchmark Report (`benchmark_report.json`)**")
        st.json(bundle_res["benchmark_report"])
# --- Downloads ---
st.subheader("Downloads")
for fpath, label in [
    (ablation_path, "Download ablation_e2.csv"),
    (test_path, "Download test_summary.csv"),
    (ext_path, "Download external_baselines_e2.csv"),
    (int_sum_path, "Download intersectional_summary_e2.csv"),
    (unc_sum_path, "Download uncertainty_summary_e2.csv"),
    (search_path, "Download auto_search_e2.csv"),
    (xdev_path, "Download cross_device_bench_e2.csv"),
    (exp_lay_path, "Download explain_layers_e2.csv"),
    (exp_imp_path, "Download explain_prediction_impact_e2.csv"),
    (cert_sum_path, "Download fairness_cert_summary_e2.csv"),
    (cert_pair_path, "Download fairness_cert_paired_e2.csv"),
    (energy_path, "Download energy_audit_e2.csv"),
    (monitor_path, "Download continual_monitor_e2.csv"),
    (mo_cand_path, "Download multi_obj_candidates_e2.csv"),
    (mhw_rec_path, "Download multi_hw_recommendations_e2.csv"),
    (arena_csv_path, "Download battle_arena_scores_e2.csv"),
]:
    if fpath.exists():
        st.download_button(label, fpath.read_bytes(), file_name=fpath.name)

for fname, label in [
    ("B7a_e2_s42_fp32.onnx", "Download B7a FP32 ONNX (36.6 MB)"),
    ("B7a_e2_s42_int8.onnx", "Download B7a INT8 ONNX (9.5 MB)"),
]:
    fpath = Path("artifacts") / fname
    if fpath.exists():
        st.download_button(label, fpath.read_bytes(), file_name=fname)