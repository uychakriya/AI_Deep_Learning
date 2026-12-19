import numpy as np
from BackpropMnt import *
from Sigmoid import *

# Globally set NumPy print options
np.set_printoptions(suppress=True, precision=15) 

def TestBackpropMmt():
    X = np.array([[0, 0, 1],
                  [0, 1, 1],
                  [1, 0, 1],
                  [1, 1, 1]])
    
    D = np.array([[0],
                  [1],
                  [1],
                  [0]])
    
    W1 = 2*np.random.random((4, 3)) - 1
    W2 = 2*np.random.random((1, 4)) - 1
    
    for _epoch in range(10000):
        W1, W2 = BackPropMmt(W1, W2, X, D)
    print("Practice by student: 34. Uy Chakriya")   
    N = 4
    for k in range(N):
        x  = X[k, :].T
        v1 = np.matmul(W1, x)
        y1 = Sigmoid(v1)
        v  = np.matmul(W2, y1)
        y  = Sigmoid(v)
        # print(y)
        print(f"{y[0]:.15f}")

if __name__ == '__main__':
    TestBackpropMmt()