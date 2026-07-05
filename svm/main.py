import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import pandas as pd


# # create blobs
# X, y = make_blobs(40, centers=2, random_state=20)
#
# # fit the model
# clf = svm.SVC(kernel='linear', C=1)
# clf.fit(X, y)
#
# # display
# plt.scatter(X[:, 0], X[:, 1], c=y, s=30, cmap=plt.cm.Paired)
# plt.show()
#
#
# # predict new data
# newData = [[3, 4], [5, 6]]
# print(clf.predict(newData))
#
#


# iris = load_iris()
# # print(iris.feature_names)
# df = pd.DataFrame(iris.data, columns=iris.feature_names)
# # print(df.head())
# df['target'] = iris.target
# # print()
# # print(df[df.target == 2].head())
#
#
# # how to make a new column from nothing
# df['flower_names'] = df.target.apply(lambda x: iris.target_names[x])
# # print(df.head())
#
# # seperate the data
# df0 = df[df.target == 0]
# df1 = df[df.target == 1]
# df2 = df[df.target == 2]
# # print(df0.head())
#
#
# X = df.drop(['target', 'flower_names'], axis='columns')
# y = df.target
#
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
#
# # creating amodel
# model = SVC(kernel='linear')
# model.fit(X_train, y_train)
# print(model.score(X_test, y_test))

from sklearn.datasets import load_breast_cancer


cancer = load_breast_cancer()

df = pd.DataFrame(cancer.data)
# print(list(cancer.feature_names))
df['target'] = cancer.target

# print(df.head())
X = df.drop(['target'], axis='columns')
y = df.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
# print(X_train.shape)
# print(df[df.target==8].head())

# creating model
# linear kernel svm
model = SVC(kernel='linear', C=100, gamma=10)
model.fit(X_train, y_train)
print(model.score(X_test, y_test))