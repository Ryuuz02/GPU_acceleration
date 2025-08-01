import numpy as np
from numba import cuda, float32
import math
import time

G = 6.67430e-11  # force from gravity
TPB = 128  # thread # per block

# GPU kernel to compute gravitational forces between n-bodies
@cuda.jit
def compute_forces(x, y, mass, fx, fy):
    i = cuda.grid(1)
    if i >= x.shape[0]:
        return

    # Initializing forces and values for gravity calculation
    fx_i = 0.0
    fy_i = 0.0
    xi, yi, mi = x[i], y[i], mass[i]

    for j in range(x.shape[0]):
        if i != j:
            # Gravitational force calculation
            dx = x[j] - xi
            dy = y[j] - yi
            dist_sqr = dx * dx + dy * dy + 1e-10
            inv_dist = 1.0 / math.sqrt(dist_sqr)
            inv_dist3 = inv_dist * inv_dist * inv_dist

            F = G * mass[j] * mi * inv_dist3
            fx_i += F * dx
            fy_i += F * dy


    fx[i] = fx_i
    fy[i] = fy_i

def main():
    N = 100000
    steps = 10

    # Random Initial positions
    x = np.random.rand(N).astype(np.float32) * 1e11
    y = np.random.rand(N).astype(np.float32) * 1e11
    # Empty array for velocities
    vx = np.zeros(N, dtype=np.float32)
    vy = np.zeros(N, dtype=np.float32)
    # Random mass
    mass = (np.random.rand(N) * 1e22).astype(np.float32)

    # Empty array for forces in x and y directions
    fx = np.zeros(N, dtype=np.float32) 
    fy = np.zeros(N, dtype=np.float32)

    # Move to GPU
    d_x = cuda.to_device(x)
    d_y = cuda.to_device(y)
    d_mass = cuda.to_device(mass)
    d_fx = cuda.to_device(fx)
    d_fy = cuda.to_device(fy)

    blocks = (N + TPB - 1) // TPB

    start = time.time()

    for step in range(steps):
        compute_forces[blocks, TPB](d_x, d_y, d_mass, d_fx, d_fy)
        fx = d_fx.copy_to_host()
        fy = d_fy.copy_to_host()
        vx += fx / mass * 1  # Δt = 1
        vy += fy / mass * 1
        x += vx * 1
        y += vy * 1
        d_x = cuda.to_device(x)
        d_y = cuda.to_device(y)

    end = time.time()
    print(f"Simulated {steps} steps in {end - start:.2f} seconds.")

if __name__ == "__main__":
    main()
