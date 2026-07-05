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

regressor = tree.DecisionTreeRegressor(random_state=0)
regressor = regressor.fit(X_train, y_train)
y_pred = regressor.predict([[10, 4000]])
if y_pred[0] == 0:
    print(f"Not purchased {int(y_pred[0])}")
else:
    print(f"Purchased {int(y_pred[0])}")


fig = plt.figure(figsize=(25, 20))
tree.plot_tree(regressor, feature_names=['Age', 'AnnualSalary'], class_names=['Purchased'])
# plt.show()