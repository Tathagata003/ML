import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tensorflow as tf
from keras import layers
from keras.datasets import fashion_mnist
from keras.models import Sequential
from keras.layers import Dense, Activation, Dropout, Flatten

from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

#loading data
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# plt.figure(figsize=(10,10))
# for i in range(25):
#     plt.subplot(5,5,i+1)
#     plt.xticks([])
#     plt.yticks([])
#     plt.grid(False)
#     plt.imshow(X_train[i], cmap=plt.cm.binary)
#     plt.xlabel(class_names[X_test[i]])
# plt.show()
# print(X_test)
# normalizing the data
X_train, X_test = X_train/255, X_test/255
print(X_train.shape)


#reshaping data from 2D to 1D using flatten data used to reshape the data
X_train = Flatten()(X_train)
X_test = Flatten()(X_test)
print(X_train.shape)

# print(X_train[0])



# building the model
model = tf.keras.models.Sequential()
model.add(tf.keras.layers.Dense(128,input_shape=(784, ), activation='relu'))
model.add(Dense(10, activation='softmax'))

# compile the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['Accuracy'])
print(X_train.shape, y_train.shape)
# training the model
model.fit(X_train, y_train, epochs=5)
print(X_test.shape, y_test.shape)
loss, accuracy = model.evaluate(X_test, y_test)
print("loss: "+str(loss)+" accuracy: "+str(accuracy))


y_pred = model.predict(X_test)

y_pred_labels = [np.argmax(i) for i in y_pred]
cm = confusion_matrix(y_test, y_pred_labels)

import seaborn as sn
plt.figure()
sn.heatmap(cm, annot=True, fmt='d')
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()






# def softmax(input_vector):
#     ex = [math.exp(j) for j in input_vector]
#     suma = sum(ex)
#     p = [round(math.exp(i)/suma, 2) for i in input_vector]
#     return p
#
# print(softmax([3.2,1.3,0.2,0.8]))

