import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

M = 10000
b = 4

# Simulera M utfall med parameter b.
x = stats.rayleigh.rvs(scale=b, size=M)

# Skapa figur och plotta histogrammet.
#plt.figure()
#plt.hist(x, 40, density=True)

# ML-skattning
est_ml = np.sqrt(np.mean(x**2) / 2)

# MK-skattning
est_mk = np.mean(x) * np.sqrt(2 / np.pi)

# Plotta de två skattningarna.
"""
plt.plot(est_ml, 0.2, 'r*', markersize=10)
plt.plot(est_mk, 0.2, 'g*', markersize=10)
plt.plot(b, 0.2, 'bo')
plt.show()
"""

# print(f"ML-skattning: {est_ml:.3f}")
# print(f"MK-skattning: {est_mk:.3f}")
# print(f"Sant: {b:.3f}")


# Skapa figur.
plt.figure()

# Visa histogrammet.
plt.hist(x, 40, density=True)

# Plotta täthetsfunktionen för den skattade parametern.
x_grid = np.linspace(np.min(x), np.max(x), 60)
pdf = stats.rayleigh.pdf(x_grid, scale=est_ml)
"""
pdf2 = stats.rayleigh.pdf(x_grid, scale=est_mk)
plt.plot(x_grid, pdf2, 'g')
"""
plt.plot(x_grid, pdf, 'r')
plt.show()
