import pandas as pd
import matplotlib.pyplot as plt
plt.style.use('./deeplearning.mplstyle')
import math
import numpy as np
from lab_utils_common import *
from lab_utils_multi import *
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler



df = pd.read_csv('dataset.csv')

array = df.values
X = df[["age" , "experience"]].values
Y = df["income"].values


print("*"*50)

X_train = X[:17]
Y_train = Y[:17]
X_test = X[17:22]
Y_test = Y[17:22]


def cost_function(X,y,w,b):
    m = X.shape[0] #number of examples , for 1 : number of features
    J = 0
    for i in range(0,m):
        f_wb_i = np.dot(X[i],w) + b
        J += (f_wb_i - y[i])**2
        
    J = 1/(2*m)*J
    return J


def compute_gradient(X, y, w, b): 
    m,n = X.shape #(number of examples, number of features)
    dj_dw = np.zeros((n,))
    dj_db = 0.
    
    for i in range(m):  
        err = ( np.dot(X[i],w) + b ) - y[i]
        for j in range(n):
            dj_dw[j] = dj_dw[j] + err * X[i,j]
        dj_db += err
    dj_dw = dj_dw / m                                
    dj_db = dj_db / m                                
        
    return dj_dw, dj_db



def LinearRegression(X , y ,w_in, b_in, alpha, num_iters):
    
    J_history = []
    p_history = []
    w = w_in
    b = b_in
    
    for i in range(num_iters):
        dj_dw , dj_db = compute_gradient(X , y , w , b)
        
        w = w - alpha*dj_dw
        b = b - alpha*dj_db
        
        if i<100000:
            J_history.append(cost_function(X,y,w,b))
            p_history.append([w,b])
            
        if i% math.ceil(num_iters/10) ==0 :
            print(f"Iteration {i:4}: Cost {J_history[-1]:0.2e} ")
        
    return w , b ,  J_history, p_history


m,n = X_test.shape
w_init = np.zeros((n,))
b_init = 0
iterations = 1000
tmp_alpha = 1.0e-2
X_mean = X_train.mean(axis=0)
X_std = X_train.std(axis=0)
X_stand = (X_train - X_mean)/X_std
w_final , b_final , J_hist , p_hist = LinearRegression(X_stand , Y_train , w_init , b_init , tmp_alpha , iterations)

print(f"w found by gradient descent: ({w_final})")

print(f"b found by gradient descent: ({b_final})")


X_test_mean = X_test.mean(axis=0)
X_test_std = X_test.std(axis=0)
X_test_stand = (X_test - X_mean)/X_std
for i in range(len(Y_test)):
    print(f"prediction: {np.dot(X_test_stand[i], w_final) + b_final}, target value: {Y_test[i]}")

Y_predict = np.dot(X_test_stand , w_final) + b_final

plt.scatter(X_test_stand[:,0], Y_test, label='Actual')
plt.scatter(X_test_stand[:,0], Y_predict, label='Predicted')
plt.xlabel("Age (standardized)")
plt.ylabel("Income")
plt.legend()
plt.show()

scaler = StandardScaler()
X_norm = scaler.fit_transform(X_test)

sgdr = SGDRegressor(max_iter=1000)
sgdr.fit(X_norm, Y_test)
print(sgdr)
print(f"number of iterations completed: {sgdr.n_iter_}, number of weight updates: {sgdr.t_}")

b_norm = sgdr.intercept_
w_norm = sgdr.coef_
print(f"model parameters:                   w: {w_norm}, b:{b_norm}")

Y_predict_sgd = sgdr.predict(X_norm)
print(f"prediction using np.dot() and sgdr.predict match: {(Y_predict == Y_predict_sgd).all()}")

plt.scatter(X_test_stand[:,0], Y_test, label='Actual')
plt.scatter(X_test_stand[:,0], Y_predict_sgd, label='Predicted using sgd')
plt.xlabel("Age (standardized)")
plt.ylabel("Income")
plt.legend()
plt.show()