import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix

iris = pd.read_csv('IRIS.csv')
# print(iris.head())
iris.replace(to_replace='Iris-setosa', value='0')
iris.replace(to_replace='Iris-versicolor', value='1')
iris.replace(to_replace='Iris-virginica', value='2')

print(iris.head())
# sns.pairplot(data=iris, hue='species')
# plt.show()
X = iris.iloc[:, [0,1]].values
y = iris.iloc[:, 4].values

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

from sklearn.svm import SVC
model = SVC(kernel='linear')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
print(f"classification report:\n {report}\n"
      f"confusion matrix:\n {cm}\n"
      f"accuracy score: {accuracy}")

# plotting the hyperplane
h =.02 # step size in the mesh

x_min, x_max = X[:, 0].min()-1, X[:, 0].max()+1
y_min, y_max = X[:, 1].min()-1, X[:, 1].max()+1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()])

# Put the result into a color plot
Z = Z.reshape(xx.shape)
plt.set_cmap(plt.cm.Paired)
plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.8)
plt.axis('tight')

# Plot also the training points
plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm)
plt.xlabel('Sepal length')
plt.ylabel('Sepal width')
plt.title("Linear SVM")

plt.show()

