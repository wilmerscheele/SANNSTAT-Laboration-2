import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Parametrar
M = 10000
b = 4

# Simulera M utfall med parameter b.
x = stats.rayleigh.rvs(scale=b, size=M)

# ML-skattning: b_hat = sqrt(mean(x^2)/2)
est_ml = np.sqrt(np.mean(x**2) / 2)

# MK-skattning: samma uttryck (E[X^2] = 2b^2)
est_mk = np.sqrt(np.mean(x**2) / 2)

print(f"Sant b:      {b}")
print(f"ML-skattning: {est_ml:.4f}")
print(f"MK-skattning: {est_mk:.4f}")

# Skapa figur och plotta histogrammet.
plt.figure()
plt.hist(x, 40, density=True)

# Plotta de två skattningarna.
plt.plot(est_ml, 0.2, 'r*', markersize=10)
plt.plot(est_mk, 0.2, 'g*', markersize=10)
plt.plot(b, 0.2, 'bo')
plt.show()