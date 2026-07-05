import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tensorflow as tf
from keras import layers
from keras.datasets import fashion_mnist
from keras.models import Sequential
from keras.layers import MaxPooling2D, Conv2D, Dense, Activation, Dropout, Flatten
from keras.optimizers import SGD, Adam

from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split


# loading the dataset
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

X_train, X_test = X_train/255, X_test/255
shape = X_train.shape
print(shape)


# building the model
# using 2 conv layers and 2 max-pooling, 2 dense layers of 64 units
model = Sequential()
model.add(Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu', input_shape=(28, 28, 1)))
model.add(MaxPooling2D(pool_size=(2, 2), strides=2))
model.add(Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2), strides=2))
# model.add(Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu'))
# model.add(MaxPooling2D(pool_size=(2, 2), strides=2))
# model.add(Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu'))
# model.add(MaxPooling2D(pool_size=(2, 2), strides=2))

model.add(Dropout(0.2))

model.add(Flatten())
# model.add(Dense(128, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(10, activation='softmax'))

# compile the model for image classification
# adam gives best optimization, loss function sparse categorical crossentropy is good for multiple class classification
# involving integer labels and not one-hot encoded vector
# optimizer = Adam(0.0001)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])


print(X_train.shape)
# training the model
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1)


# Access accuracy and loss from the training history
train_loss = history.history['loss']
train_accuracy = history.history['accuracy']
val_loss = history.history['val_loss']
val_accuracy = history.history['val_accuracy']

# Print the final accuracy and loss values
final_train_loss = train_loss[-1]
final_train_accuracy = train_accuracy[-1]
final_val_loss = val_loss[-1]
final_val_accuracy = val_accuracy[-1]

print("Final Training Loss:", round(final_train_loss, 4))
print("Final Training Accuracy:", round(final_train_accuracy, 4))
print("Final Validation Loss:", round(final_val_loss, 4))
print("Final Validation Accuracy:", round(final_val_accuracy, 4))

# Access loss and accuracy of test dataset
loss, accuracy = model.evaluate(X_test, y_test)

# print the loss and accuracy
print("Final Testing Loss:", round(loss, 4))
print("Final Testing Accuracy:", round(accuracy, 4))

# prediction the confusion matrix
y_pred = model.predict(X_test)
y_pred_labels = [np.argmax(i) for i in y_pred]
cm = confusion_matrix(y_test, y_pred_labels)

import seaborn as sn
plt.figure()
sn.heatmap(cm, annot=True, fmt='d')
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()



# Final Training Loss: 0.1648
# Final Training Accuracy: 0.9381
#
# Final Validation Loss: 0.2290
# Final Validation Accuracy: 0.9177
#
# Final Testing Loss: 0.2447
# Final Testing Accuracy: 0.9138