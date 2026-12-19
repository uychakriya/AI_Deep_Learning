import numpy as np

# Practice 1 (Chapter 1 - Machine Learning):
# The machine "learns" a straight line y = w*x + b from example data
# using gradient descent (no rules are programmed, only data).

def TrainLine(X, D, lr=0.01, epochs=2000):
    w = 0.0
    b = 0.0
    N = len(X)
    for _epoch in range(epochs):
        y = w*X + b              # prediction
        e = D - y                # error
        w = w + lr * np.sum(e*X) / N
        b = b + lr * np.sum(e) / N
    return w, b

def TestLine():
    # Training data generated from y = 2x + 1
    X = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    D = 2*X + 1

    w, b = TrainLine(X, D)

    print("Practice by student: 34. Uy Chakriya")
    print("Learned  w = {:.4f}, b = {:.4f}  (target: w=2, b=1)".format(w, b))
    print("Predict x=10 ->", w*10 + b, "(expected 21)")

if __name__ == "__main__":
    TestLine()
