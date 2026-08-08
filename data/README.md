# Data

This pipeline generates a synthetic daily-count dataset by default
(`src/data_prep.py:load_synthetic_data`), so it runs with zero setup.

To use a real dataset instead, drop a CSV here with at least a `date`
and a `count` column, and point `load_synthetic_data()` (or a new
`load_csv()` function you add alongside it) at the file. Good open,
freely-licensed candidates with a similar shape to real project data:

- NZTA / Waka Kotahi open data — crash and traffic volume datasets
- LINZ Data Service — public geospatial and infrastructure datasets
- Stats NZ — Infoshare time-series datasets (employment, trade, etc.)

Keep raw data files out of git (see `.gitignore`) — commit the loading
code, not the data itself.
