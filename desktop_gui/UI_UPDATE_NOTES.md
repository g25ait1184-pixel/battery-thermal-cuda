# GUI readability update (v3)

- Reworked the sidebar brand into a two-line BATTERY / THERMAL header.
- Added a dark brand card and explicit transparent QLabel backgrounds to remove white label rectangles.
- Increased sidebar width and adjusted spacing and contrast.
- Improved footer text wrapping and padding.
- Changed the app to launch maximized with a practical minimum window size.
- No simulation code, CSV data, CUDA kernels, or scientific results were changed.

Launch with:
`py -3 -m pip install -r desktop_gui/requirements-gui.txt`
`py -3 desktop_gui/app.py`
