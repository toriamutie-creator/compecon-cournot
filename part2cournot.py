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