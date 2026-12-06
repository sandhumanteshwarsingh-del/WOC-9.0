import numpy as np
import feature_scaling
import metrics

def learn(X, y, alpha, iterations):
    '''
    Linear regression is of the form y = w.x + b
    w is a vector of shape (n,) and b is a scalar
    '''
    #X = feature_scaling.scale(X) # Will scale X normally, returns (m,n) matrix
    #mean, std = feature_scaling.calculate(X) # Will return mean, std for each feature of shape (n,)
    m, n = X.shape
    w=np.zeros(n)
    b=0
    for _ in range(iterations):
        #calculate predictions on the current selection of w and b
        y_pred = np.dot(X, w) + b #y_pred will take shape (m,)
        #update w and b simultaneously for this iteration using gradient descent
        error = y_pred - y
        #dw = error x X / m
        dw = np.dot(X.T, error)/m
        db = np.mean(error)
        w = w - alpha*dw
        b = b - alpha*db
        '''
        //To be implemented later
        One thing we have to keep care of is that the values of w returned are scaled down with mean and std
        '''
    return w, b

def predict(x, w, b):
    return np.dot(x, w) + b
    

def score(X, y, w, b):
    y_pred = np.dot(X, w) + b
    return metrics.rsquare(y, y_pred)
