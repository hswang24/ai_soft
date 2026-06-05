import numpy as np
import pandas as pd
import time
start=time.perf_counter()
gprime = 0.03
H = 100.0
beta = 2.3e-11

c0 = np.sqrt(gprime * H)
LR = np.sqrt(c0 / beta)

N = 101
Ly = 6.0 * LR
y = np.linspace(-Ly, Ly, N)
dy = y[1] - y[0]

modes = [0, 1, 2]

lambda_x_km_list = np.array([20000.0, 10000.0, 5000.0, 3000.0, 2000.0])
lambda_x_m_list = lambda_x_km_list * 1000.0
k_list = 2.0 * np.pi / lambda_x_m_list

A = np.zeros((N, N))

for i in range(N):
    A[i, i] = 2.0 / dy**2 + beta**2 * y[i]**2 / c0**2

for i in range(N - 1):
    A[i, i + 1] = -1.0 / dy**2
    A[i + 1, i] = -1.0 / dy**2

eigvals, eigvecs = np.linalg.eigh(A)

for j in range(eigvecs.shape[1]):
    max_abs = np.max(np.abs(eigvecs[:, j]))
    eigvecs[:, j] = eigvecs[:, j] / max_abs
    mid = N // 2
    if eigvecs[mid, j] < 0:
        eigvecs[:, j] = -eigvecs[:, j]

mode_rows = []
disp_rows = []

for n in modes:
    lam = eigvals[n]
    v = eigvecs[:, n]

    dvdy = np.zeros_like(v)
    dvdy[0] = (v[1] - v[0]) / dy
    dvdy[1:-1] = (v[2:] - v[:-2]) / (2.0 * dy)
    dvdy[-1] = (v[-1] - v[-2]) / dy

    for lambda_x_km, k in zip(lambda_x_km_list, k_list):
        omega = -beta * k / (k**2 + lam)

        cg = beta * (k**2 - lam) / (k**2 + lam)**2

        denom = c0**2 * k**2 - omega**2

        h_amp = H * (omega * dvdy - beta * k * y * v) / denom

        disp_rows.append({
            "n": n,
            "lambda_x_km": lambda_x_km,
            "k": k,
            "lambda_n": lam,
            "omega": omega,
            "cg": cg
        })

        for yi, vi, hi in zip(y, v, h_amp):
            mode_rows.append({
                "n": n,
                "lambda_x_km": lambda_x_km,
                "k": k,
                "y": yi,
                "v": vi,
                "h_amp": hi
            })

mode_df = pd.DataFrame(mode_rows)
disp_df = pd.DataFrame(disp_rows)

mode_df.to_csv(
    "rossby_modes.csv",
    index=False,
    float_format="%.8e"
)

with open("dispersion.txt", "w", encoding="utf-8") as f:
    f.write("n lambda_x_km k lambda_n omega cg\n")
    for _, row in disp_df.iterrows():
        f.write(
            f"{int(row['n'])} "
            f"{row['lambda_x_km']:.8e} "
            f"{row['k']:.8e} "
            f"{row['lambda_n']:.8e} "
            f"{row['omega']:.8e} "
            f"{row['cg']:.8e}\n"
        )
end=time.perf_counter()
print("c0 =", f"{c0:.8e}", "m/s")
print("LR =", f"{LR:.8e}", "m")
print("Ly =", f"{Ly:.8e}", "m")
print("dy =", f"{dy:.8e}", "m")

print("\nSelected wavelengths and k:")
for lx_km, k in zip(lambda_x_km_list, k_list):
    print(f"lambda_x = {lx_km:.8e} km, k = {k:.8e} 1/m")

print("\nFirst three eigenvalues:")
for n in modes:
    print(f"n = {n}, lambda_n = {eigvals[n]:.8e}")

print("\nOutput files:")
print("rossby_modes.csv")
print("dispersion.txt")
print("time:", end - start, "seconds")