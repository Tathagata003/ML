import numpy
from sklearn import datasets, linear_model
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error
import pandas as pd


# simple linear regression
# dia = datasets.load_diabetes()
# print(dia.keys())
#
# # ['data', 'target', 'frame', 'DESCR', 'feature_names', 'data_filename', 'target_filename', 'data_module']
# dia_X = dia.data[:, np.newaxis, 2]
#
# # print(dia_X)
#
#
# # features
# X_train = dia_X[:-20]
# X_test = dia_X[-10:]
# # labels
# y_train = dia.target[:-20]
# y_test = dia.target[-10:]

csv = pd.read_csv('Salary_Data.csv')

X = csv.iloc[:, 0].values.reshape(-1,1)
y = csv.iloc[:, 1].values.reshape(-1,1)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = 0)

model = linear_model.LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
error = mean_squared_error(y_test, y_pred)
coef = model.coef_
intercept = model.intercept_
print(f'error :{error} coefficient :{coef} intercept :{intercept}')

plt.scatter(X_test, y_test, color='blue')
plt.plot(X_test, y_pred, color='red')
plt.show()


