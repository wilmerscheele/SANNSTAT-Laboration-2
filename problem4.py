import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Ladda datafilen.
birth = np.loadtxt('birth.dat')

# Kolumnindex (Python börjar på 0):
#  kol 3  -> index 2  : barnets födelsevikt
#  kol 6  -> index 5  : moderns ålder   (kontrollera i birth.txt!)
#  kol 8  -> index 7  : moderns längd   (kontrollera i birth.txt!)
#  kol 9  -> index 8  : moderns vikt    (kontrollera i birth.txt!)
#
# OBS: Verifiera kolumnnumren mot birth.txt – de kan skilja sig!

fig, axs = plt.subplots(2, 2, figsize=(10, 8))

axs[0, 0].hist(birth[:, 2], bins=30)
axs[0, 0].set_title('Födelsevikt (g)')

axs[0, 1].hist(birth[:, 5], bins=30)
axs[0, 1].set_title('Moderns ålder')

axs[1, 0].hist(birth[:, 7], bins=30)
axs[1, 0].set_title('Moderns längd (cm)')

axs[1, 1].hist(birth[:, 8], bins=30)
axs[1, 1].set_title('Moderns vikt (kg)')

plt.tight_layout()
plt.show()

# Definiera filter beroende på om modern röker (kolumn 20
# är 3) eller inte (kolumn 20 är 1 eller 2). Notera att
# eftersom indexering i Python börjar med noll så betecknas
# kolumn 20 med indexet 19.
non_smokers = (birth[:, 19] < 3)
smokers = (birth[:, 19] == 3)

# Extrahera födelsevikten (kolumn 3) för de två kategorierna
x = birth[non_smokers, 2]
y = birth[smokers, 2]

# Skapa en stor figur.
plt.figure(figsize=(8, 8))

# Plotta ett låddiagram över x.
plt.subplot(2, 2, 1)
plt.boxplot(x)
plt.axis([0, 2, 500, 5000])

# Plotta ett låddiagram över y.
plt.subplot(2, 2, 2)
plt.boxplot(y)
plt.axis([0, 2, 500, 5000])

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

plt.show()