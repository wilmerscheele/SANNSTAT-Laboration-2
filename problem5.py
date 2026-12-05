import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Ladda datafilen.
birth = np.loadtxt('birth.dat')

x = birth[:, 2] # Födelsevikt
x = x[~np.isnan(x)]

y = birth[:, 3] # Moderns ålder
y = y[~np.isnan(y)]

z = birth[:, 15] # Moderns längd
z = z[~np.isnan(z)]


JB_x = stats.jarque_bera(x)
JB_y = stats.jarque_bera(y)
JB_z = stats.jarque_bera(z)


plt.figure(figsize=(8.5, 8))

plt.subplot(2, 2, 1)
_ = stats.probplot(x, plot=plt)
plt.title(f'Födelsevikt JB-test: p-värde = {JB_x.pvalue:.4e}')

plt.subplot(2, 2, 2)
_ = stats.probplot(y, plot=plt)
plt.title(f'Moderns ålder JB-test: p-värde = {JB_y.pvalue:.4e}')

plt.subplot(2, 2, 3)
_ = stats.probplot(z, plot=plt)
plt.title(f'Moderns längd JB-test: p-värde = {JB_z.pvalue:.4f}')

plt.tight_layout()
plt.show()


