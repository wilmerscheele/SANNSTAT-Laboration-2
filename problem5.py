import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Ladda datafilen.
birth = np.loadtxt('birth.dat')

x = birth[:, 2] # Födelsevikt
x = x[~np.isnan(x)]

y = birth[:, 15] # Moderns längd
y = y[~np.isnan(y)]

z = birth[:, 14] # Moderns vikt
z = z[~np.isnan(z)]

w = birth[:, 3] # Moderns ålder
w = w[~np.isnan(w)]

JB_x = stats.jarque_bera(x)
JB_y = stats.jarque_bera(y)
JB_z = stats.jarque_bera(z)
JB_w = stats.jarque_bera(w)

plt.figure(figsize=(8.5, 8))

plt.subplot(2, 2, 1)
_ = stats.probplot(x, plot=plt)
plt.title(f'Födelsevikt JB-test: p-värde = {JB_x.pvalue:.4e}')

plt.subplot(2, 2, 2)
_ = stats.probplot(y, plot=plt)
plt.title(f'Moderns längd JB-test: p-värde = {JB_y.pvalue:.4f}')

plt.subplot(2, 2, 3)
_ = stats.probplot(z, plot=plt)
plt.title(f'Moderns vikt JB-test: p-värde = {JB_z.pvalue:.4e}')

plt.subplot(2, 2, 4)
_ = stats.probplot(w, plot=plt)
plt.title(f'Moderns ålder JB-test: p-värde = {JB_w.pvalue:.4e}')

plt.tight_layout()
plt.show()


