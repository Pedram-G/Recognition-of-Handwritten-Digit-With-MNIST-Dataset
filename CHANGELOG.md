# Changelog

## 1.1.0 — 2027-01-01

- Gradio sketchpad demo (`app.py`, optional `demo` extra).
- Multi-seed retraining of the best architecture (`mnist-multiseed`),
  reporting mean ± sample std; shipped model remains seed 42.
- ONNX export with parity check and latency benchmark
  (`mnist-export-onnx`, optional `onnx` extra).
- Error analysis and Grad-CAM figure (`scripts/error_analysis.py`).
- Persian RTL README (`README.fa.md`).

## 1.0.0 — 2026-12-29

- Six CNN architectures under one reproducible protocol; best test
  accuracy 99.20% (case 2), packaged with tests and CI.
