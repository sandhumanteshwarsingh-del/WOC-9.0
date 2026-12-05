import numpy as np

def mse(y_true, y_predicted):
    count=y_true.shape[0]
    mse=(1/count)*(np.sum((y_true-y_predicted)**2))
    return mse

def mae(y_true, y_predicted):
    count=y_true.shape[0]
    mae=(1/count)*(np.abs(y_predicted-y_true).sum())
    return mae
    
def rsquare(y_true, y_predicted):
    model_error=np.sum((y_true-y_predicted)**2)
    base_model_error=np.sum((np.mean(y_true)-y_true)**2)
    return 1-model_error/base_model_error
        