import numpy as np

def mse(y_true, y_predicted):
    mse = 0
    count = 0
    for i in range(len(y_true)):
        y_i = y_true[i]
        y_predicted_i = y_predicted[i]
        mse+=(y_i - y_predicted_i)**2
        count+=1
    return mse/count

        