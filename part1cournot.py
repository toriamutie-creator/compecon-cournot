import os
import matplotlib.pyplot as plt
import numpy as np 
from scipy.optimize import root



alpha = 0.625

beta=np.array([0.6,0.8])

def cournot(q):
    """Return f(how far each firm is from its best choice)and J(the Jacobian)at q=[q1,q2]."""
    q1,q2=q
    beta1,beta2=beta

    Q=q1+q2
    #Output
    P=Q **(-alpha)
    #Price
    dp=-alpha * Q **(-alpha -1)
    #slope of the price curve
    d2p=-alpha * (-alpha -1)*Q **(-alpha -2)


    #FIRST ORDER CONDITION
    f =np.array([
        P +dp * q1 -beta1 * q1,
        P +dp * q2 -beta2 * q2])
     #Jacobian
    J= np.array([
        [2 * dp +d2p * q1-beta1, dp +d2p * q1],
        [dp + d2p * q2 ,2 * dp+d2p * q2 -beta2],
          ])
    return f,J

f_start, J_start = cournot(np.array([0.2, 0.2]))
print("f at the starting guess (0.2, 0.2):", f_start)

f_answer, J_answer = cournot(np.array([0.8396, 0.6888]))
print ("f at the document's answer:", f_answer)

print ("J at the starting guess:")
print (J_start)

#Newton's method
q=np.array([0.2,0.2])

tolerance = 1e-10

max_rounds= 40
print()
print("Newton's method:")
path=[q.copy()]
for k in range(max_rounds):
    f,J= cournot(q)
    step= -np.linalg.solve(J,f)
    q= q +step
    path.append(q.copy())
    change=np.max(np.abs(step))
    print(f"round {k + 1}: q1 = {q[0]:.10f}, q2 = {q[1]:.10f}, change = {change:.1e}")
    if change < tolerance :
      break
Q=q.sum()
P= Q**(-alpha)
print()
print (f"Firm 1 produces {q[0]:.4f}")
print(f"Firm 2 produces {q[1]:.4f}")
print(f"Total output {Q:.4f}")
print(f"Market price {P:.4f}")

# -Scipy

result = root(cournot, x0=[0.2, 0.2], jac=True)
print()
print("SciPy's answer:", result.x)
print("Did SciPy succeed?", result.success)
print("Biggest difference from our Newton answer:", np.max(np.abs(result.x - q)))

# ---------------------------------------------
# Figure: where each firm is happy, and Newton's path
# ------------------------------
grid = np.linspace(0.1, 1.3, 200)        # 200 values of q between 0.1 and 1.3
Q1, Q2 = np.meshgrid(grid, grid)         # every (q1, q2) combination on that grid
F, _ = cournot([Q1, Q2])                 # f at every point (we don't need J here)

path = np.array(path)

fig, ax = plt.subplots(figsize=(6, 6))
ax.contour(Q1, Q2, F[0], levels=[0], colors="tab:blue")
ax.contour(Q1, Q2, F[1], levels=[0], colors="tab:orange")
ax.plot(path[:, 0], path[:, 1], "o--", color="black", label="Newton's path")
ax.plot(q[0], q[1], "*", color="red", markersize=15, label="Equilibrium")
ax.plot([], [], color="tab:blue", label="Firm 1 happy (f1 = 0)")
ax.plot([], [], color="tab:orange", label="Firm 2 happy (f2 = 0)")
ax.set_xlabel("q1 (firm 1 output)")
ax.set_ylabel("q2 (firm 2 output)")
ax.set_title("Two-firm Cournot equilibrium")
ax.legend()

os.makedirs("figures", exist_ok=True)
fig.savefig("figures/example1_cournot.png", dpi=150, bbox_inches="tight")
print("Figure saved to figures/example1_cournot.png")
plt.show()