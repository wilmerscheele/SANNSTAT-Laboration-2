import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import tools 

data = np.loadtxt('moore.dat')

x = data[:, 0]
w = np.log(data[:, 1])

X = np.array([np.ones(len(x)), x]).T

beta_hat, _ = tools.regress(X, w)

plt.scatter(x, w)
plt.plot(x, X @ beta_hat, color='red')
plt.title(f'log(y) = {beta_hat[0]:.3f} + {beta_hat[1]:.3f} * x', color='red')
plt.xlabel('x')
plt.ylabel('log(y)')

plt.show()

# Bilda residualerna.
res = w - X @ beta_hat  # Skillnaden mellan observerade och predikterade värden.

# Skapa figur.
plt.figure(figsize=(4, 8))

# Plotta kvantil-kvantil-plot för residualerna.
plt.subplot(2, 1, 1)
_ = stats.probplot(res, plot=plt)  # Jämför residualerna med en normalfördelning.

# Plotta histogram för residualerna.
plt.subplot(2, 1, 2)
plt.hist(res, density=True)  # Residualerna i histogramform.
plt.show()

log_y = beta_hat[0] + beta_hat[1] * 2025
y_2025 = np.exp(log_y)
print(f"Skattning för y när x=2025: {y_2025:.3e}")

"""
p_value = stats.jarque_bera(res).pvalue  
print(f"p-värde: {p_value:.4e}")
"""