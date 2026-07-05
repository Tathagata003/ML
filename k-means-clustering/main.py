import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
import plotly.express as px
#
# data = pd.read_csv('dataset.csv')
# # print(data.shape[0])
# print(data.keys())

import csv
import os

# with open('dataset.csv', 'r') as csv_file:
#     csv_reader = csv.reader(csv_file)
#
#     with open('data.csv', 'w') as new_file:
#         csv_writer = csv.writer(new_file, delimiter='\t')

df = pd.read_csv('data.csv')
# df[['cgpa','iq']] = df['cgpa\tiq'].str.split('\t', expand=True)
# df.drop(['cgpa\tiq'], axis=1, inplace=True)
#
# df.to_csv('data.csv', index=False)
# plt.scatter(df['cgpa'], df['iq'])
# plt.show()



# predicting the number of clusters
# wcs = []
# for i in range(1, 11):
#     km = KMeans(n_clusters=i)
#     km.fit_predict(df)
#     wcs.append(km.inertia_)
#
# plt.plot(range(1, 11), wcs)
# plt.show()


# X = df.iloc[:, :].values
# km = KMeans(n_clusters=4)
# y = km.fit_predict(X)
# plt.scatter(X[y == 0, 0], X[y == 0, 1], color='blue')
# plt.scatter(X[y == 1, 0], X[y == 1, 1], color='red')
# plt.scatter(X[y == 2, 0], X[y == 2, 1], color='green')
# plt.scatter(X[y == 3, 0], X[y == 3, 1], color='orange')
# plt.xlabel("cgpa")
# plt.ylabel('iq')
# plt.show()


centroids = [(-5,-5,5), (5,5,-5), (3.5,-2.5,4), (-2.5,2.5,-4)]
cluster_std = [1,1,1,1]

X, y = make_blobs(n_samples=200, n_features=3, centers=centroids, cluster_std=cluster_std, random_state=1)

fig = px.scatter_3d(X[:, 0], X[:, 1], X[:, 2])
fig.show()