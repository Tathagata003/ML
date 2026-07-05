import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
# print(X_train[0])

# plt.imshow(X_test[3], cmap="gray") # Import the image
# plt.show() # Plot the image

# Normalize the train dataset
#  normalize it by scaling the pixels value in a range from 0 to 1 instead of being from 0 to 255
# this increases the accuracy
X_train = tf.keras.utils.normalize(X_train)
X_test = tf.keras.utils.normalize(X_test)

# flattening 2D -> 1D
X_train = X_train.reshape(len(X_train), 28*28)
X_test = X_test.reshape(len(X_test), 28*28)

print(X_train.shape)

# making a model neural network
model = tf.keras.Sequential([
    tf.keras.layers.Dense(10, input_shape=(784,), activation='sigmoid')
])

model.compile(
   optimizer='adam',
   loss='sparse_categorical_crossentropy',
   metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=4)
model.evaluate(X_test, y_test)

y_pred = model.predict(X_test)

# pred = np.argmax(y_pred[3])
# print(pred)

y_predict_labels = [np.argmax(i) for i in y_pred]
# confusion matrix
# visualising the predictions
cm = tf.math.confusion_matrix(labels=y_test, predictions=y_predict_labels)

import seaborn as sn
plt.figure()
sn.heatmap(cm, annot=True, fmt='d')
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()


