# Battery Thermal Digital Twin — Conference GUI

Independent Python desktop GUI for the supplied `battery-thermal-cuda` repository. No Prajvix integration.

## Included research views
- Research overview with V1–V5 benchmark and five-seed AI summaries.
- Thermal field view of `results/thermal_map.csv` (stored 256 × 256 numeric field).
- CUDA V1–V5 comparison across CPU, GPU, tiled and halo implementations at selectable grid sizes.
- CUDA streams comparison for 1, 2, 4 and 8 streams.
- Physics–AI five-seed evaluation and end-to-end runtime comparisons.
- NASA validation view using `results/validation_summary_V1_V4.csv`, with the empty `NASA_validation_summary.csv` row count disclosed.
- Digital Twin options 1–6 as documented in the repository README.
- Build and console controls using the repository's documented nvcc flags.

## Windows setup
1. Install Python 3.10 or newer.
2. From the repository root run:
   ```powershell
   py -3 -m pip install -r desktop_gui/requirements-gui.txt
   py -3 desktop_gui/app.py
   ```
3. Or double-click `desktop_gui/run_gui.bat`.

For live CUDA compile/run, use an NVIDIA CUDA-capable computer with the CUDA Toolkit and a compatible host C++ compiler. An Intel HD Graphics 520 system cannot execute the NVIDIA CUDA kernels. It can run this GUI and display the included results.

## Linux
```bash
python3 -m pip install -r desktop_gui/requirements-gui.txt
python3 desktop_gui/app.py
```

## Data integrity notes
- All charts read the CSV artifacts included in this repository.
- The V5 2048² row in `results/results_MODEL_V5.csv` reports Halo runtime 19.829 ms, Halo speedup 1115.38×, and Halo bandwidth 506.666 GB/s.
- `ai/results/five_seed_summary.csv` reports Residual MLP RMSE 0.1683401 °C (mean across five seeds).
- `results/thermal_map.csv` is a 256 × 256 numeric field; the GUI labels its color scale as stored field values rather than asserting an undocumented unit.
- `results/NASA_validation_summary.csv` is empty in the supplied ZIP. The existing `results/validation_summary_V1_V4.csv` reports `Center_Within_NASA_Range=False` for V1–V4. The GUI makes this limitation visible; do not present it as successful NASA validation.
- The AI metrics are scalar maximum-temperature prediction metrics, not spatial heatmap predictions.
- The GUI does not create simulated benchmark data and does not claim live GPU telemetry.

## Live execution
The root README documents options 1–6. The GUI invokes those existing options and uses the root README's compile flags. Build and live execution are intended for a CUDA-capable NVIDIA host. On a non-NVIDIA laptop, use the artifact pages for conference presentation or run the executable in Colab and transfer updated CSVs into the same repository paths.
