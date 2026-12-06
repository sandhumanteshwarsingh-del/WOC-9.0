import numpy as np

def calculate(X):
    '''
    Function takes a numpy array(our data matrix (m,n) shape in any case)
    Function outputs mean and standard deviation numpy arrays of n dimension (n,) respectively
    '''
    std_dev = np.std(X, axis=0)
    mean = np.mean(X, axis=0)
    return mean, std_dev

def scale(X):
    '''
    Function scales down each of the n columns of the matrix
    outputs a matrix (m,n) shape that is scaled down
    '''
    mean, std_dev = calculate(X)
    #This is the rare case that every element is equal to its mean
    #To avoid 0/0, we replace denominator with a dummy non-zero number, 1 in this case
    std_dev[std_dev == 0] = 1
    X = (X-mean)/std_dev #Z distribution transformation
    return X
