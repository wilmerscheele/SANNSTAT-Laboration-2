import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Ladda data.
y = np.loadtxt('wave_data.dat')   

# Plotta en bit av signalen samt histogrammet.

plt.figure(figsize=(4, 8))
plt.subplot(2, 1, 1)
plt.plot(y[:100])
# plt.plot(y)
plt.subplot(2, 1, 2)
plt.hist(y, density=True)
plt.show()

# MK-skattning

n = len(y)
est = np.mean(y) * np.sqrt(2 / np.pi)

# Beräkna kvantilerna och standardavvikelsen för medelvärdet.
alpha = 0.05

lambda_alpha_2 = stats.norm.ppf(1 - alpha / 2)
D = np.sqrt(4/np.pi - 1) * est / np.sqrt(n)

# Beräkna undre och övre gränserna.

upper_bound= est + lambda_alpha_2 * D
lower_bound = est - lambda_alpha_2 * D

print(f"MK-skattning: {est:.3f}")
print(f"Konfidensintervall: [{lower_bound:.3f}, {upper_bound:.3f}]")

## Problem 3: Konfidensintervall (forts.)
# Plotta histogrammet och skattningen.

plt.figure()
plt.hist(y, density=True)
plt.plot(lower_bound, 0.6, 'g*', markersize=10)
plt.plot(upper_bound, 0.6, 'g*', markersize=10)

# Plotta täthetsfunktionen med den skattade parametern.

x_grid = np.linspace(np.min(y), np.max(y), 60)
pdf = stats.rayleigh.pdf(x_grid, scale=est)
plt.plot(x_grid, pdf, 'r')
plt.show()