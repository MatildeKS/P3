# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 20:40:45 2026

@author: Mira
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

mc = 6.28
mp = 0.25
l = 0.281
g = 9.82

fc = 3.2
fp = 0.0041
alpha = 0.0005
s = 20

#System A matrix
A = np.array([
    [0, 1, 0, 0],
    [0, -fc*s/mc, mp*g/mc, (-fp*s-alpha)/(mc*l)],
    [0, 0, 0, 1],
    [0, -fc*s/(mc*l),
     g/l*(1+mp/mc),
     (-fp*s-alpha)/l**2*(1/mp+1/mc)]
])

#System B matrix
B = np.array([[0],[1/mc],[0],[1/(l*mc)]])

K_1 = np.array([[-34.33162119, -155.18723447, 534.00571163, 64.34510668]])

K_2 = np.array([[-313.40338934, -292.50303108, 817.9635402, 109.53809263]])

A_BK =A-B@K_1

#Reduced 2x2 A
A_reduced = np.array([
    [0, 1],
    [A_BK[3, 2], A_BK[3, 3]]
])


#Limits for the axes
x_lim = 0.5
y_lim = 5

#Initial conditions
initial_conditions = [
    [0.05, 0],
    [-0.05, 0],
    [0, 0.1],
    [0, -0.1],
    [0.1, 0.1],
    [-0.1, 0.1],
    [0.1, -0.1],
    [-0.1, -0.1],
    [0.2, 0],
    [-0.2, 0]
]

#Find eigenvalues
eigenvalues, eigenvectors = np.linalg.eig(A_reduced)
eigenvaluesABK, eigenvectorsABK = np.linalg.eig(A_BK)

#We define the system
def system(t, z):
    return A_reduced @ z

#Create the vector field
x = np.linspace(-x_lim, x_lim, 30)
y = np.linspace(-y_lim, y_lim, 30)

X, Y = np.meshgrid(x, y)

U = A_reduced[0, 0]*X + A_reduced[0, 1]*Y
V = A_reduced[1, 0]*X + A_reduced[1, 1]*Y

#Plot the phase plane
fig, ax = plt.subplots(figsize=(7, 7))

ax.streamplot(
    X, Y, U, V,
    color='dimgray',
    density=0.7,
    arrowsize=2.0,
    linewidth=0.8
)

#Plotting the trajectories
for z0 in initial_conditions:

    #Forward time
    sol_forward = solve_ivp(
        system,
        [0, 10],
        z0,
        t_eval=np.linspace(0, 10, 500)
    )

    #Backward time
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

ax.set_xlabel(r'$\theta$', fontsize=14)
ax.set_ylabel(r'$\dot{\theta}$', fontsize=14)

ax.axhline(0, color='black', linewidth=0.6)
ax.axvline(0, color='black', linewidth=0.6)

ax.grid(alpha=0.25)
ax.set_aspect('auto')

plt.tight_layout()
plt.show()
