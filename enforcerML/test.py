import metrics
import numpy as np

def main():
    print(metrics.mse(np.array([1, 2, 3]), np.array([2,2,4])))
    print(metrics.mae(np.array([1, 2, 3]), np.array([2,2,4])))

if __name__ == "__main__":
    main()
