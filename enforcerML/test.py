import metrics
import feature_scaling
import numpy as np

def main():
    print(metrics.mse(np.array([1, 2, 3]), np.array([2,2,4])))
    print(metrics.mae(np.array([1, 2, 3]), np.array([2,2,4])))
    print(metrics.rsquare(np.array([3, 5, 7, 9]), np.array([20, 20, 30, 30])))
    print("----------")
    X = np.array([[1, 10],
              [2, 20],
              [3, 60]])
    mean, std = feature_scaling.calculate(X)
    print(mean, std)
    X = feature_scaling.scale(X)
    print(X)
    print("----------")
    

if __name__ == "__main__":
    main()
