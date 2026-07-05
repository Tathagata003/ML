import numpy
from sklearn import datasets, linear_model
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
import math


csv = pd.read_csv('framingham.csv')
# print(csv)
X = csv.iloc[:, [1,4,8,9]].values.reshape(-1, 1)
y = csv.iloc[:, 15].values.reshape(-1, 1)
from sklearn.preprocessing import StandardScaler
st_x = StandardScaler()
X = st_x.fit_transform(X)
y = st_x.fit_transform(y)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = 0)


model = linear_model.LogisticRegression()
model.fit(X_train, y_train)



y_pred = model.predict(X_test)
coef = model.coef_
intercept = model.intercept_
log_odds = X*coef+intercept
odds = numpy.exp(log_odds)
probability = odds/(1+odds)

# confusion matrix
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, model.classes_).plot()

# plot too visualize
# X_new = np.linspace(0, 3, 50).reshape(-1, 1)
# y_prob = model.predict_proba(X_new)
# plt.plot(X_new, y_prob[:, -1], 'g-', label='virginica')
# plt.show()
