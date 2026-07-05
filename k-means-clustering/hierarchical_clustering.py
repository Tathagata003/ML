import scipy.cluster.hierarchy as shc
import numpy as nm
import matplotlib.pyplot as mtp
import pandas as pd
import csv


# df = pd.read_csv('dataset.csv')
#
# df[['cgpa','iq']] = df['cgpa\tiq'].str.split('\t', expand=True)
# df.drop(['cgpa\tiq'], axis=1, inplace=True)
#
# df.to_csv('data.csv', index=False)
dataset = pd.read_csv('data.csv')

X = dataset.iloc[:, [0, 1]].values
# dendro = shc.dendrogram(shc.linkage(X, method="ward"))

# show the dendrogram
# mtp.title("Dendrogram Plot")
# mtp.ylabel("Euclidean Distances")
# mtp.xlabel("Customers")
# mtp.show()


# training the hierarchical model on dataset
from sklearn.cluster import AgglomerativeClustering

# n_clusters=5: It defines the number of clusters
# affinity='euclidean': It is a metric used to compute the linkage.
# linkage='ward': It reduces the variance in each cluster.
hc = AgglomerativeClustering(n_clusters=4, affinity='euclidean', linkage='ward')
y_pred = hc.fit_predict(X)


#visulaizing the clusters
mtp.scatter(X[y_pred == 0, 0], X[y_pred == 0, 1], s = 100, c = 'blue', label = 'Cluster 1')
mtp.scatter(X[y_pred == 1, 0], X[y_pred == 1, 1], s = 100, c = 'green', label = 'Cluster 2')
mtp.scatter(X[y_pred== 2, 0], X[y_pred == 2, 1], s = 100, c = 'red', label = 'Cluster 3')
mtp.scatter(X[y_pred == 3, 0], X[y_pred == 3, 1], s = 100, c = 'cyan', label = 'Cluster 4')
# mtp.scatter(X[y_pred == 4, 0], X[y_pred == 4, 1], s = 100, c = 'magenta', label = 'Cluster 5')
mtp.title('Clusters of students')
mtp.xlabel('cgpa')
mtp.ylabel('iq')
mtp.legend()
mtp.show()