import numpy as np

# Practice 2 (Chapter 2 - Neural Network Using Python):
# A single-layer neural network (3 inputs -> 1 output, sigmoid)
# trained with the delta rule (SGD).

def Sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def DeltaSGD(W, X, D, alpha=0.9):
    for k in range(len(X)):
        x = X[k, :].T
        d = D[k]

        v = np.dot(W, x)
        y = Sigmoid(v)

        e     = d - y
        delta = y*(1-y) * e
        W     = W + alpha * delta * x   # delta rule
    return W

def TestDeltaRule():
    X = np.array([[0, 0, 1],
                  [0, 1, 1],
                  [1, 0, 1],
                  [1, 1, 1]])

    # Output equals the first input (a linearly separable problem)
    D = np.array([0, 0, 1, 1])

    W = 2*np.random.random(3) - 1

    for _epoch in range(10000):
        W = DeltaSGD(W, X, D)

    print("Practice by student: 34. Uy Chakriya")
    for k in range(len(X)):
        y = Sigmoid(np.dot(W, X[k, :]))
        print("input {} -> output {:.6f} (target {})".format(X[k], y, D[k]))

if __name__ == "__main__":
    TestDeltaRule()
