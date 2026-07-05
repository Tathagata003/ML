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

# using information gain as the ASM
# criterion is 'entropy' for information gain
# default is 'gini' for gini index
clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=5)
clf = clf.fit(X_train, y_train)
# tree.plot_tree(clf)
y_pred = clf.predict(X_test)
# plt.show()
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
print(f"classification report:\n {report}\n"
      f"confusion matrix:\n {cm}\n"
      f"accuracy score: {accuracy}")

# visualising the decision tree with plot_tree

fig = plt.figure(figsize=(25, 20))
tree.plot_tree(clf, feature_names=['Age', 'AnnualSalary'], class_names=['Purchased'])
plt.show()
