import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

birth = np.loadtxt('birth.dat')

# Definiera filter beroende på om modern röker (kolumn 20
# är 3) eller inte (kolumn 20 är 1 eller 2). 

non_smokers = (birth[:, 19] < 3)
smokers = (birth[:, 19] == 3)

# Extrahera födelsevikten (kolumn 3) för de två kategorierna
x = birth[non_smokers, 2]
y = birth[smokers, 2]

delta = np.mean(x) - np.mean(y)

# Vi vill hitta konfidensintervallet för skillnaden i medelvärden. 
# x och y approximativt normalfördelade och oberoende.
# Vi kan använda t-fördelningen för att beräkna konfidensintervallet.

alpha = 0.05

n_x = len(x)
n_y = len(y)

s_x = np.std(x, ddof=1) # Stickprovsstandardavvikelse för icke-rökare
s_y = np.std(y, ddof=1) # Stickprovsstandardavvikelse för rökare

dof = n_x + n_y - 2  # Frihetsgrader för t-fördelningen

s = np.sqrt(((n_x - 1) * s_x**2 + (n_y - 1) * s_y**2) / dof)  # Antar att variansen är lika för rökare och icke-rökare

t_alpha_2 = stats.t.ppf(1-alpha/2, dof)

lower_bound = delta - t_alpha_2 * s * np.sqrt(1/n_x + 1/n_y)

upper_bound = delta + t_alpha_2 * s * np.sqrt(1/n_x + 1/n_y)

print(f"Skillnaden i medelvärden är: {delta:.3f}")
print(f"Konfidensintervallet för skillnaden i medelvärden är: [{lower_bound:.3f}, {upper_bound:.3f}]")
