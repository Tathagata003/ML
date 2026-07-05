import tensorflow as tf
import warnings
import matplotlib.pyplot as plt
import matplotlib as mpl
plt.rcParams['patch.force_edgecolor'] = True
plt.style.use('fivethirtyeight')
mpl.rc('patch', edgecolor='dimgray', linewidth=1)
import numpy as np
from IPython.core.interactiveshell import InteractiveShell
InteractiveShell.ast_node_interactivity = 'last_expr'
warnings.filterwarnings('ignore')


# this is ANN and see the accuracy is very small like 30%
# this ANN also takes a lot of time to compile

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# load cifar10 dataset
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()
y_train = y_train.flatten()

def image_show(X, y, i):
    # plt.figure(figsize=(2, 2))
    plt.title(CLASSES[y[i]])
    plt.imshow(X[i], extent=[0, 5, 0, 5]  )
    plt.show()

# image_show(X_train, y_train, 0)

X_train = tf.keras.utils.normalize(X_train)
X_test = tf.keras.utils.normalize(X_test)

# making a model neural network
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(32, 32, 3)), # flattening 2D -> 1D
    tf.keras.layers.Dense(3000, activation='relu'), # hidden layer added
    tf.keras.layers.Dense(1000, activation='relu'), # hidden layer added
    tf.keras.layers.Dense(10, activation='sigmoid') # output layer added
])
model.compile(
   optimizer='adam',
   loss='sparse_categorical_crossentropy',
   metrics=['accuracy']
)
from sklearn.metrics import confusion_matrix, classification_report
y_pred = model.predict(X_test)
y_predict_labels = [np.argmax(i) for i in y_pred]


model.fit(X_train, y_train, epochs=4)
print(f"Classification Report : \n",  classification_report(y_test, y_predict_labels))