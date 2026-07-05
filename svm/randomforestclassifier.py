import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn import tree
from sklearn.model_selection import train_test_split

cars = pd.read_csv('car_data.csv')
cars.replace(to_replace='Male', value=0)
cars.replace(to_replace='Female', value=1)
print(cars.head())
X, y = cars.iloc[:, [2, 3]], cars.iloc[:, 4]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)  # 70% training and 30% test

from sklearn.ensemble import RandomForestClassifier

# n_estimators= The required number of trees in the Random Forest
# criterion= It is a function to analyze the accuracy of the split.
clf = RandomForestClassifier(n_estimators=1, max_depth=5, criterion='gini', random_state=0)
# for gini index n_estimators=1, max_depth=5, accuracy = .9333
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
print(f"classification report:\n {report}\n"
      f"confusion matrix:\n {cm}\n"
      f"accuracy score: {accuracy}")

# Finding the maximum accuracy
# scores = {}
# for k in range(1, 100):
#     clf = RandomForestClassifier(n_estimators=k, max_depth=6, criterion='entropy')
#     # for gini index n_estimators=1, max_depth=5, accuracy = .9333
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#     accuracy = accuracy_score(y_test, y_pred)
#     scores[k] = accuracy
# key = [k for k in scores.keys() if scores[k] == max(scores.values())]
# print(f"max accuracy is {max(scores.values())} for k: {key[-1]}")


# visualising randomforest classifier
fig = plt.figure(figsize=(20, 20))
tree.plot_tree(clf.estimators_[0], feature_names=['Age', 'AnnualSalary'], class_names=['Purchased'], filled=True, impurity=True, rounded=True)
plt.show()

# import graphviz
# from sklearn.tree import export_graphviz
#
# dot_data = export_graphviz(clf.estimators_[0],
#                            feature_names=['Age', 'AnnualSalary'],
#                            class_names=['Purchased'],
#                            filled=True, impurity=True,
#                            rounded=True)
#
# graph = graphviz.Source(dot_data, format='png')
# graph.render('car data')
