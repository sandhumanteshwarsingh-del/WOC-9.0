import numpy as np

def mse(y_true, y_predicted):
    '''
    mse stands for mean squared error
    formula for mse = (1/m)(sum(y_i-y_predicted_i)^2)
    '''
    y_true = np.asarray(y_true).reshape(-1)
    y_predicted = np.asarray(y_predicted).reshape(-1)
    count=y_true.shape[0]
    mse=(1/count)*(np.sum((y_true-y_predicted)**2))
    return mse

def mae(y_true, y_predicted):
    '''
    mae stands for mean absolute error
    formula for mae = (1/m)(sum|y_i-y_predicted_i|)
    '''
    y_true = np.asarray(y_true).reshape(-1)
    y_predicted = np.asarray(y_predicted).reshape(-1)
    count=y_true.shape[0]
    mae=(1/count)*(np.abs(y_predicted-y_true).sum())
    return mae
    
def rsquare(y_true, y_predicted):
    '''
    rsquare is the R squared error (R^2)
    formula for rsquare is R^2 = 1 - sum((y_i-y_true)^2)/sum((y_true_mean-y_true)^2)
    returns 0 if y_true values are all equal but 1 if y_true values are all equal and model also predicts it, then it is perfect predection
    '''
    y_true = np.asarray(y_true).reshape(-1)
    y_predicted = np.asarray(y_predicted).reshape(-1)
    model_error=np.sum((y_true-y_predicted)**2)
    base_model_error=np.sum((np.mean(y_true)-y_true)**2)
    if base_model_error==0:
        if model_error == 0:
            return 0
        else:
            return 1
    return 1-model_error/base_model_error
        