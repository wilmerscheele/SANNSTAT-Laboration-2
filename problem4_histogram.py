import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Ladda datafilen.
birth = np.loadtxt('birth.dat')

# Plotta histogram över födelsevikt, moderns ålder, moderns vikt och moderns längd.  
plt.figure(figsize=(8, 8))

plt.subplot(2, 2, 1)
plt.hist(birth[:, 2], 10)
plt.title('Födelsevikt')

plt.subplot(2, 2, 2)
plt.hist(birth[:, 3], 10)
plt.title('Moderns ålder')

plt.subplot(2, 2, 3)
plt.hist(birth[:, 14], 10)
plt.title('Moderns vikt')

plt.subplot(2, 2, 4)
plt.hist(birth[:, 15], 10)
plt.title('Moderns längd')

plt.show()