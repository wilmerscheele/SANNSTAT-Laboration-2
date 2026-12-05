import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

birth = np.loadtxt('birth.dat')

# Definiera filter beroende på om modern dricker (kolumn 26
# är 2) eller inte (kolumn 26 är 0 eller 1). 
non_drinkers = (birth[:, 25] < 2)
drinkers = (birth[:, 25] == 2)

print(np.sum(birth[:, 25] == 2))

# Extrahera födelsevikten (kolumn 3) för de två kategorierna
x = birth[non_drinkers, 2]
x = x[~np.isnan(x)]
y = birth[drinkers, 2]
y = y[~np.isnan(y)]

# Skapa en stor figur.
plt.figure(figsize=(8, 8))

# Plotta ett låddiagram över x.
plt.subplot(2, 2, 1)
plt.boxplot(x)
plt.axis([0, 2, 500, 5000])
plt.title('Födelsevikt, icke-drickare')

# Plotta ett låddiagram över y.
plt.subplot(2, 2, 2)
plt.boxplot(y)
plt.axis([0, 2, 500, 5000])
plt.title('Födelsevikt, drickare')

# Beräkna kärnestimator för x och y. Funktionen
# gaussian_kde returnerar ett funktionsobjekt som sedan
# kan evalueras i godtyckliga punkter.
kde_x = stats.gaussian_kde(x)
kde_y = stats.gaussian_kde(y)

# Skapa ett rutnät för vikterna som vi kan använda för att
# beräkna kärnestimatorernas värden.
min_val = np.min(birth[:, 2])
max_val = np.max(birth[:, 2])
grid = np.linspace(min_val, max_val, 60)

# Plotta kärnestimatorerna.
plt.subplot(2, 2, (3, 4))
plt.plot(grid, kde_x(grid), 'b')
plt.plot(grid, kde_y(grid), 'r')
plt.title('Kärnestimatorer för födelsevikt: icke-drickare (blå) och drickare (röd)')


plt.show()
