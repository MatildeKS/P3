# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 08:56:29 2026

@author: matil
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# Load data
# --------------------------------------------------

df = pd.read_csv(
    "K-matrix_OG.txt",
    header=None,
    names=["x", "theta", "dx", "dtheta", "u", "theta_measured"]
)

# x og u bliver lavet til floats
df["x"] = pd.to_numeric(df["x"], errors="coerce")
df["u"] = pd.to_numeric(df["u"], errors="coerce")

df_subset = df.iloc[3089:27077]

#K-matrix_OG.txt: 3089:38000 (Første 160 sek: 3089:27077)(Første 100 sek: 3089:18081)(Fuld forsøg: 3089:38146)
#K-matrix_8.txt: 6690:46700  (Første 160 sek: 6690:30678)(Fuld forsøg: 6690:46836)
#K-matrix_10_1.txt: 1256:25509 (første 160 sek: 1256:25244)
#K-matrix_10_2.txt: 1616:32151
#K-matrix_10_3.txt: 2669:15959 (første 80 sekunder: 2669:14663)


# --------------------------------------------------
# Time vector
# --------------------------------------------------

Ts = 0.00667  # s
t = np.arange(len(df_subset)) * Ts

# --------------------------------------------------
# Convert angles
# --------------------------------------------------

theta_deg = np.rad2deg(df_subset["theta"])

# shift measured angle by pi, then convert to degrees
theta_measured_deg = np.rad2deg(
    df_subset["theta_measured"] + np.pi
)


# --------------------------------------------------
# Combined layout
# --------------------------------------------------

fig = plt.figure(figsize=(12, 6))

gs = fig.add_gridspec(2, 2)

# Angle on left
ax_ang = fig.add_subplot(gs[:, 0])

# Position and current on right
ax_pos = fig.add_subplot(gs[0, 1])
ax_cur = fig.add_subplot(gs[1, 1])

# Angle
ax_ang.plot(t, theta_deg)
ax_ang.set_title("Angle")
ax_ang.set_xlabel("Time [s]")
ax_ang.set_ylabel("θ [deg]")
#ax_ang.set_ylim(-3, 3)          # Fixed angle axis
ax_ang.grid(True)

# Cart position
ax_pos.plot(t, df_subset["x"])
ax_pos.set_title("Cart Position")
ax_pos.set_ylabel("x [m]")
ax_pos.set_ylim(0, 0.89)        # Fixed position axis
ax_pos.grid(True)

# Motor current
ax_cur.plot(t, df_subset["u"])
ax_cur.set_title("Motor Current")
ax_cur.set_xlabel("Time [s]")
ax_cur.set_ylabel("Current [A]")
ax_cur.set_ylim(-30, 15)        # Fixed current axis
ax_cur.grid(True)

plt.tight_layout()
plt.show()