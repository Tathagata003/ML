
from sklearn import neighbors, metrics
from sklearn.model_selection import train_test_split


# csv = pd.read_csv("music.csv")
# x = csv.drop(columns=["genre"])
# y = csv["genre"]
# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
#
# model = DecisionTreeClassifier()
# model.fit(x, y)
# # predictions = model.predict(x_test)
# # score = accuracy_score(y_test, predictions)
# # print(score)
# tree.export_graphviz(model, out_file="music-recommendor.dot",
#                      feature_names=["age", 'gender'],
#                      class_names=sorted(y.unique()),
#                      label='all',
#                      rounded=True,
#                      filled=True
#                      )




#  knn classification
#
# data = pd.read_csv('car.data')
#
#
# X = data[[
#     'buying',
#     'maint',
#     'safety'
# ]].values
#
# y = data[['class']]
#
# # print(X, y)
#
# # convertion the data using labelencoder
# Le = LabelEncoder()
# for i in range(len(X[0])):
#     X[:, i] = Le.fit_transform(X[:, i])
#
# # print(X)
#
# # y
# label_mapping = {
#     'unacc': 0,
#     'acc': 1,
#     'good': 2,
#     'vgood': 3
# }
#
# y['class'] = y['class'].map(label_mapping)
# print(np.array(y))


# create model
# knn = neighbors.KNeighborsClassifier(n_neighbors=15, weights='uniform')
#
# X_test, X_train, y_train, y_test = train_test_split(X, y, test_size=0.2)
# knn.fit(X_train, y_train)
#
#
# predictions = knn.predict(X_test)
#
# cm = metrics.confusion_matrix(y_test, predictions)
# print(cm)
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
# random forest model

X, y = datasets.make_classification()
X_train, y_train, X_test, y_test = train_test_split(X, y, test_size=0.2)

# print(X_train.shape, y_train.shape)

model = RandomForestClassifier()
model.fit(X_train, y_train)
prediction = model.predict(X_test)
accuracy = metrics.accuracy_score(y_train, prediction)
print(f'accuracy : {accuracy} predictions : {prediction}')

