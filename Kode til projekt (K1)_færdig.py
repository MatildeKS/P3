# -*- coding: utf-8 -*-
"""
Created on Tue Nov 17 11:43:48 2026

@author: matil
"""

import numpy as np
import scipy.linalg as la
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# =====================================================
# Parameters
# =====================================================

g = 9.82
l = 0.281

mp = 0.250 #OBS PÅ VÆGTEN AF PENDULET
mc = 6.28

fc = 3.2
fp = 4.1e-3
alpha = 0.5e-3

s = 20.0

l_r = 0.89
i_max = 4.58
K_T = 93.4e-3
r_p = 0.028

# =====================================================
# State-space matrices
# =====================================================

A = np.array([
    [0.0, 1.0, 0.0, 0.0],
    [0.0, -fc*s/mc, mp*g/mc, (-fp*s-alpha)/(mc*l)],
    [0.0, 0.0, 0.0, 1.0],
    [0.0, -fc*s/(mc*l),
     g/l*(1+mp/mc),
     (-fp*s-alpha)/l**2*(1/mp + 1/mc)]
])

B = np.array([
    [0],
    [1/mc],
    [0],
    [1/(l*mc)]
])

# =====================================================
# Max values (Bryson's rule)
# =====================================================

cart_max = l_r/2
cart_velocity_max = 0.5

theta_max_deg = 10
theta_velocity_max_deg = 60

theta_max = np.deg2rad(theta_max_deg)
theta_velocity_max = np.deg2rad(theta_velocity_max_deg)

u_force_max = (K_T*i_max)/r_p

# =====================================================
# LQR tuning matrices
# =====================================================

Q = np.diag([
    1/(cart_max**2),
    1/(cart_velocity_max**2),
    1/(theta_max**2),
    1/(theta_velocity_max**2)
])

R = np.array([
    [1/(u_force_max**2)]
])

print("Q = ")
print(Q)

print("R = ")
print(R)

# =====================================================
# Riccati equation
# =====================================================

P = la.solve_continuous_are(A, B, Q, R)

K = np.linalg.inv(R) @ B.T @ P

print("P =")
print(P)

print("\nK =")
print(K)

# =====================================================
# Closed-loop system
# =====================================================

def closed_loop(t, x):

    u = -K @ x

    dx = A @ x + B.flatten()*u

    return dx

# =====================================================
# Initial angles [deg]
# =====================================================

theta0_deg_list = [
    5,
    10,
    15
]

# =====================================================
# Simulation settings
# =====================================================

t_span = (0, 5)

t_eval = np.linspace(
    t_span[0],
    t_span[1],
    2000
)

# =====================================================
# Plot angle responses with settling time
# =====================================================

plt.figure(figsize=(10, 5))

# Settling band [deg]
tol = 0.1

for theta0_deg in theta0_deg_list:

    theta0 = np.deg2rad(theta0_deg)

    x0 = np.array([
        0.0,
        0.0,
        theta0,
        0.0
    ])

    sol = solve_ivp(
        closed_loop,
        t_span,
        x0,
        t_eval=t_eval
    )

    theta_deg = np.rad2deg(sol.y[2])

    # -------------------------------------------------
    # Find settling time
    # -------------------------------------------------
    settling_time = None

    for i in range(len(theta_deg)):
        if np.all(np.abs(theta_deg[i:]) <= tol):
            settling_time = sol.t[i]
            break

    # -------------------------------------------------
    # Plot angle response
    # -------------------------------------------------
    line, = plt.plot(
    sol.t,
    theta_deg,
    label=rf"$\theta_0={theta0_deg:.0f}^\circ$"
)

    # -------------------------------------------------
    # Plot settling time
    # -------------------------------------------------
    if settling_time is not None:

        plt.axvline(
        settling_time,
        color=line.get_color(),
        linestyle='--',
        linewidth=1.5,
        alpha=0.8,
        label=(
            rf"$\theta_0={theta0_deg:.0f}^\circ$ "
            rf"$t_s={settling_time:.2f}$ s"
            )
        )



plt.grid(True)
plt.xlabel("Time [s]")
plt.ylabel(r"$\theta$ [deg]")
plt.title("Pendulum Angle with Settling Time")
plt.legend(loc="best", fontsize=12)
plt.tight_layout()
plt.show()

# =====================================================
# Cart position plot
# =====================================================

plt.figure(figsize=(10,5))

for theta0_deg in theta0_deg_list:

    theta0 = np.deg2rad(theta0_deg)

    x0 = np.array([
        0.0,
        0.0,
        theta0,
        0.0
    ])

    sol = solve_ivp(
        closed_loop,
        t_span,
        x0,
        t_eval=t_eval
    )

    cart_pos = sol.y[0]

    max_cart = np.max(np.abs(cart_pos))

    plt.plot(
        sol.t,
        cart_pos,
        label=(
            f"$\\theta_0={theta0_deg:.0f}^\\circ$"
        )
    )

plt.axhline(
    cart_max,
    color='r',
    linestyle='--',
    label=f"Cart limit = {cart_max:.3f} m"
)

plt.axhline(
    -cart_max,
    color='r',
    linestyle='--'
)

plt.title("Cart Position")
plt.xlabel("Time [s]")
plt.ylabel("Position [m]")
plt.grid(True)
plt.legend(fontsize=12)
plt.tight_layout()
plt.show()


# =====================================================
# Motor current plot
# =====================================================

plt.figure(figsize=(10,5))

for theta0_deg in theta0_deg_list:

    theta0 = np.deg2rad(theta0_deg)

    x0 = np.array([
        0.0,
        0.0,
        theta0,
        0.0
    ])

    sol = solve_ivp(
        closed_loop,
        t_span,
        x0,
        t_eval=t_eval
    )

    U = np.zeros(len(sol.t))

    for k in range(len(sol.t)):
        x = sol.y[:, k]
        U[k] = float(-K @ x)

    motor_current = U * r_p / K_T

    max_current = np.max(np.abs(motor_current))

    plt.plot(
        sol.t,
        motor_current,
        label=(
            f"$\\theta_0={theta0_deg:.0f}^\\circ$"
        )
    )

plt.axhline(
    i_max,
    color='r',
    linestyle='--',
    label=f"$i_{{max}}$ = {i_max:.2f} A"
)

plt.axhline(
    -i_max,
    color='r',
    linestyle='--'
)

plt.title("Motor Current")
plt.xlabel("Time [s]")
plt.ylabel("Current [A]")
plt.grid(True)
plt.legend(fontsize=12)
plt.tight_layout()
plt.show()