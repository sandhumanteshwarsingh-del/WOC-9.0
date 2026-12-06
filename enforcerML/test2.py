import numpy as np

def main():
    X = np.array([[1, 2], [3, 4], [5, 6]])
    w = np.array([0, 0])
    y_pred = np.dot(X, w)
    print(y_pred.shape)
    print(X.shape, w.shape)

main()