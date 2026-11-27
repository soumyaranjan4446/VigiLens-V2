# VigiLens V2 — Object-Centric Dual-Stream Video Anomaly Detection & Localization

**VigiLens V2** is a causal, CPU-ready surveillance anomaly detection and per-object localization framework that extends VigiLens's dual-stream `ModalityAwareFusion` + `Causal 2-Layer LSTM` design with tracked motion dynamics (`TrackDynamicsModel`), perspective-normalized optical flow grids, warmup-safe temporal smoothing, dual-threshold hysteresis, and real-time bounding-box localization in Streamlit.

---

## Verified Benchmark Highlights

| Benchmark | Metric | V1 Baseline | **VigiLens V2** | Improvement |
| :--- | :--- | :---: | :---: | :---: |
| **UCSD Ped2** *(Corrected Official GT: `1,648` pos / `362` neg across all 12 clips)* | Global ROC-AUC | `69.11%` | **`87.33%`** | **`+18.22 pts`** |
| **UCSD Ped2** *(Corrected Official GT)* | Global Average Precision (AP) | `86.57%` | **`97.23%`** | **`+10.66 pts`** |
| **UCSD Ped2** *(Calibrated `p95/p80`, `H=15`)* | Precision / FPR / Event Recall | — | **`99.23%` / `2.49%` / `12/12 (100%)`** | Real-time localization |
| **VidLLVIP Holdout** *(Scenes `09 & 13`, paired `RGB+IR`)* | ROC-AUC / AP | `58.08%` / `32.19%` | **`60.62%` / `38.94%`** | **`+2.54` AUC / `+6.75` AP** |

Full ablation tables, per-sequence breakdowns, and the `frameXXX.bmp` Ped2 ground-truth bug discovery are documented in [`vigilens_v2/V2_RESULTS_AND_ARCHITECTURE.md`](vigilens_v2/V2_RESULTS_AND_ARCHITECTURE.md).

---

## Architecture Overview

1. **Causal Object Tracking (`YOLOCausalTracker`)**: Tracks individual foreground entities (`YOLOv8n-seg` + `CausalIoUTracker`) instead of collapsing scenes into one crowd-diluted mask.
2. **Per-Track Causal Dynamics LSTM (`TrackDynamicsModel`)**: Learns normal pedestrian perspective speed, optical flow, and box-geometry curves strictly on `Train001–Train004`, scoring each track individually (`86.65%` Track-only ROC-AUC) to drive **GREEN (normal)** vs **RED (anomalous)** overlays.
3. **Perspective Flow Grid & Dual-Stream Scene Backbone (`VigiLensV2Model`)**: Combines tracked dynamics (`0.56`), row-normalized Farneback `12x18` flow (`0.24`), and `ModalityAwareFusion + Causal 2-Layer LSTM` appearance (`0.20`, supporting ImageNet RGB + unit-$L_2$ Market-1501 Re-ID or Thermal IR).
4. **Warmup-Safe Smoothing & Hysteresis (`smoothing.py`)**: `causal_moving_average_skip0` removes frame-0 startup bias while `CausalHysteresisDetector` (`hold_frames=15`) prevents flickering alerts.

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit test suite
pytest -q vigilens_v2/tests

# 3. Train & calibrate TrackDynamicsModel on normal Ped2 clips (when local dataset is present)
python -m vigilens_v2.training.train_v2

# 4. Evaluate on UCSD Ped2 & VidLLVIP holdout (when local datasets/caches are present)
python -m vigilens_v2.training.evaluate_v2

# 5. Launch live Streamlit V2 dashboard (per-track RED/GREEN localization)
streamlit run vigilens_v2/app.py --server.port 8501
```

Detailed usage and module layout are available in [`vigilens_v2/README.md`](vigilens_v2/README.md).
