import numpy as np 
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
for k in range(max_rounds):
    f,J= cournot(q)
    step= -np.linalg.solve(J,f)
    q= q +step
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