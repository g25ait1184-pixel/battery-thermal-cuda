# Conference demonstration checklist

- [ ] Install Python dependencies and launch `desktop_gui/app.py`.
- [ ] Check Overview, Thermal Field, CUDA V1–V5, Streams, Physics–AI and NASA Validation pages.
- [ ] Verify displayed CSVs are the expected version of your experimental results.
- [ ] Keep the repository's supplied result CSVs backed up before live runs.
- [ ] For live CUDA, use an NVIDIA CUDA-capable machine or Colab. This Intel HD Graphics 520 laptop can present the recorded artifacts but cannot run the CUDA executable.
- [ ] Clearly state that the dashboard reads recorded CSV results; it is not live telemetry.
- [ ] Do not claim successful NASA validation based on the current supplied files: `NASA_validation_summary.csv` is empty and V1–V4 center values are marked outside the NASA range in `validation_summary_V1_V4.csv`.
