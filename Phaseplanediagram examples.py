# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 21:13:17 2026

@author: Mira
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

#We can change the A matrix here.
A = np.array([
    [0.5,-1.5],
    [-1.5,0.5]
])

#Limits for the axes
x_lim = 5
y_lim = 5

#Here we choose which initial values we want to show the trajectory for.
initial_conditions = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
    [2, 1],
    [-2, 1],
    [1, 2],
    [-1, -2],
    [2, -2],
    [-2, 2]
]

#Find eigenvalues
eigenvalues, eigenvectors = np.linalg.eig(A)


#We define the system \dot{z}=Az
def system(t, z):
    return A @ z

#Create the vector field
x = np.linspace(-x_lim, x_lim, 30)
y = np.linspace(-y_lim, y_lim, 30)

X, Y = np.meshgrid(x, y)

U = A[0, 0]*X + A[0, 1]*Y
V = A[1, 0]*X + A[1, 1]*Y

#Plot the phase plane
fig, ax = plt.subplots(figsize=(7, 7))

ax.streamplot(
    X, Y, U, V,
    color='dimgray',
    density=1.0,
    arrowsize=1.5,
    linewidth=0.5
)

#Plotting the trajectories
for z0 in initial_conditions:

    # Forward time
    sol_forward = solve_ivp(
        system,
        [0, 10],
        z0,
        t_eval=np.linspace(0, 10, 500)
    )

    # Backward time
    sol_backward = solve_ivp(
        system,
        [0, -10],
        z0,
        t_eval=np.linspace(0, -10, 500)
    )

    ax.plot(
        sol_forward.y[0],
        sol_forward.y[1],
        color='blue',
        linewidth=1.4
    )

    ax.plot(
        sol_backward.y[0],
        sol_backward.y[1],
        color='blue',
        linewidth=1.4
    )

#The equilibrium point
ax.scatter(
    0, 0,
    color='black',
    s=45,
    zorder=5
)

#Formatting
ax.set_xlim(-x_lim, x_lim)
ax.set_ylim(-y_lim, y_lim)

ax.set_xlabel(r'$x$', fontsize=14)
ax.set_ylabel(r'$y$', fontsize=14)

ax.axhline(0, color='black', linewidth=0.6)
ax.axvline(0, color='black', linewidth=0.6)

ax.set_xticks([])
ax.set_yticks([])

ax.grid(alpha=0.25)
ax.set_aspect('equal')

plt.tight_layout()

plt.show()
