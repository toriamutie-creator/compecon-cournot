# compecon-cournot
Two Cournot competition models solved numerically in Python, based on the first two examples of
Randall Romero-Aguilar's *Using Python for CompEcon*. My first GitHub project.

## Example 1: Two-firm Cournot model (`part1cournot.py`)

Two firms choose output; demand is P = Q^(-0.625) and costs are ½βq² (β = 0.6, 0.8).
Solved with Newton's method written from scratch and checked against SciPy.

| | Firm 1 | Firm 2 |
|---|---|---|
| Output | 0.8396 | 0.6888 |
| Markup over marginal cost | 34% | 28% |

Market price 0.7671. The lower-cost firm produces more, and price stays above marginal cost.

![Cournot equilibrium](figures/example1_cournot.png)

## Example 2: Oligopoly supply curve by collocation (`part2cournot.py`)

Many identical firms; demand p^(-3.5), marginal cost √q + q².
Each firm's supply curve S(p) is approximated with 25 Chebyshev polynomials and solved with SciPy
(S(1.2) = 0.4650, error below 10⁻¹⁰).

![Market supply curves](figures/example2_supply_curves.png)
![Equilibrium price by number of firms](figures/example2_equilibrium_prices.png)

More firms, lower prices: 1.248 with one firm, 0.585 with 25.

## Run it

```
pip install -r requirements.txt
python part1cournot.py
python part2cournot.py
```

