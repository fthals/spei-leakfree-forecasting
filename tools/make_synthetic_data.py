"""Write SYNTHETIC monthly precipitation and temperature files in the input format of the pipeline.

The MGM station records used in the paper cannot be redistributed. These random series only have a
plausible seasonal cycle; they let you check that the code runs end to end. Results obtained with
them have no meaning.

Usage:  python3 tools/make_synthetic_data.py [output folder, default data_synthetic]
        SPEI_DATA=data_synthetic python3 src/<script>.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "data_synthetic")
STATIONS = pd.read_csv(os.path.join(os.path.dirname(HERE), "data", "stations.csv"))

rng = np.random.default_rng(2024)
years = np.repeat(np.arange(1950, 2025), 12)
months = np.tile(np.arange(1, 13), 75)
os.makedirs(OUT, exist_ok=True)
for i, row in STATIONS.iterrows():
    phase = 2 * np.pi * (months - 1) / 12
    t_mean = 12 + 2 * i % 5 + 10 * -np.cos(phase)                 # seasonal temperature (deg C)
    temp = t_mean + rng.normal(0, 1.5, len(months)) + 0.02 * (years - 1950)
    p_mean = np.clip(60 + 45 * np.cos(phase), 2, None)              # wet winters, dry summers (mm)
    prec = rng.gamma(2.0, p_mean / 2.0)
    prec[(months >= 7) & (months <= 8) & (rng.random(len(months)) < 0.3)] = 0.0
    df = pd.DataFrame({"Year": years, "Month": months, "P": prec.round(1), "T": temp.round(1)})
    df.to_csv(os.path.join(OUT, f"{row.Station}_{row.Name}.csv"), index=False)
STATIONS.to_csv(os.path.join(OUT, "stations.csv"), index=False)
print(f"synthetic data for {len(STATIONS)} stations written to {OUT}")
