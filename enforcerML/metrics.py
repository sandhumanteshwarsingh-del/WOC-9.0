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

def mae(y_true, y_predicted):
    mae=0
    count=0
    for i in range(len(y_true)):
        y_i = y_true[i]
        y_predicted_i = y_predicted[i]
        if y_i > y_predicted_i:
            tmp = y_predicted_i
            y_predicted_i = y_i
            y_i = tmp
        mae+=(y_predicted_i - y_i)
        count+=1
    return mae/count
    
        