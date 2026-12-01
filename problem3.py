import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Ladda data.
y = np.loadtxt('wave_data.dat')   # kontrollera filnamnet!

# Plotta en bit av signalen samt histogrammet.
plt.figure(figsize=(4, 8))
plt.subplot(2, 1, 1)
plt.plot(y[:100])
plt.subplot(2, 1, 2)
plt.hist(y, density=True)
plt.show()