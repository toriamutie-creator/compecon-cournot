import os
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import Chebyshev
from scipy.optimize import brentq, root

alpha = 1.0  
eta = 3.5     

a, b = 0.5, 2.0   
n = 25            

def demand(p):
    #Market demand
    return p ** (-eta)


def demand_slope(p):
    # how fast demand falls as the price rises (always negative).
    return -eta * p ** (-eta - 1)

def marginal_cost(q):
    return alpha * np.sqrt(q) + q ** 2


def firm_condition(p, q):
    #MR - MC for a firm producing q at price p. 
    return p + q / demand_slope(p) - marginal_cost(q)

print("Demand at p = 1.2:", demand(1.2))
print("Demand slope at p = 1.2:", demand_slope(1.2))
print("Marginal cost at q = 0.465:", marginal_cost(0.465))
print("MR - MC at the document's point (p = 1.2, q = 0.4650):", firm_condition(1.2, 0.4650))
print("MR - MC if the firm produced q = 1 instead:", firm_condition(1.2, 1.0))

# Collocation: build S(p) from Chebyshev polynomials
nodes = (a + b) / 2 + (b - a) / 2 * np.polynomial.chebyshev.chebpts1(n)

# 2. The supply curve, built from 25 coefficients
def supply(p, coef):
    """S(p): each firm's output at price p, as a weighted sum of Chebyshev polynomials."""
    return Chebyshev(coef, domain=[a, b])(p)


# 3. How far MR - MC is from zero at each node
def residuals(coef):
    q = supply(nodes, coef)
    return firm_condition(nodes, q)


# 4. Solve: find the 25 coefficients that make all 25 residuals zero
start = np.zeros(n)
start[0] = 1.0                     
result = root(residuals, start, tol=1e-12)
coef = result.x

print()
print("Solver succeeded?", result.success)
print("Number of times SciPy evaluated the residuals:", result.nfev)
print("Biggest residual at the nodes:", np.max(np.abs(residuals(coef))))
print("Supply at p = 1.2:", supply(1.2, coef))


# Quality check: residuals between the nodes 

prices = np.linspace(a, b, 501)                      
errors = firm_condition(prices, supply(prices, coef))

print()
print("Biggest residual anywhere between 0.5 and 2:", np.max(np.abs(errors)))

os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(prices, errors, color="tab:blue", label="Residual (MR - MC)")
ax.plot(nodes, np.zeros(n), "o", color="red", markersize=4, label="Nodes (forced to zero)")
ax.axhline(0, color="black", linewidth=0.5)
ax.set_xlabel("Price p")
ax.set_ylabel("MR - MC")
ax.set_title("How accurate is the approximation?")
ax.legend()
fig.savefig("figures/example2_residuals.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Figure saved to figures/example2_residuals.png")

#  market supply for different numbers of firms 
firm_counts = [1, 3, 5, 10, 15, 20]

fig, ax = plt.subplots(figsize=(7, 5))
for m in firm_counts:
    ax.plot(m * supply(prices, coef), prices, label=f"{m}")
ax.plot(demand(prices), prices, color="black", linewidth=3, label="Demand")
ax.set_xlabel("Quantity")
ax.set_ylabel("Price p")
ax.set_title("Market supply with more and more firms")
ax.legend(title="Number of firms")
fig.savefig("figures/example2_supply_curves.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Figure saved to figures/example2_supply_curves.png")

# equilibrium price for 1 to 25 firms 

def excess_supply(p, m):
    """Market supply minus demand at price p, with m firms. Zero at the equilibrium."""
    return m * supply(p, coef) - demand(p)


all_counts = np.arange(1, 26)                     # 1, 2, ..., 25 firms
eq_prices = [brentq(excess_supply, a, b, args=(m,)) for m in all_counts]

print()
for m, p in zip(all_counts, eq_prices):
    if m in [1, 2, 5, 10, 25]:
        print(f"{m:2d} firms: equilibrium price = {p:.4f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(all_counts, eq_prices, color="tab:blue")
ax.set_xlabel("Number of firms")
ax.set_ylabel("Equilibrium price")
ax.set_title("More competition, lower prices")
fig.savefig("figures/example2_equilibrium_prices.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Figure saved to figures/example2_equilibrium_prices.png")