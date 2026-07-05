import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import h5py
import json

import tensorflow as tf
from keras import layers
from keras.datasets import fashion_mnist
from keras.models import Sequential
from keras.layers import MaxPooling2D, Conv2D, BatchNormalization, Dense, Activation, Dropout, Flatten
from keras.optimizers import SGD, Adam
from keras.regularizers import l2
from keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import EarlyStopping

from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

SIGN = ['paper', 'rock', 'scissor']

# Initialize image data generator with rescaling
train_data_gen = ImageDataGenerator(rescale=1. / 255)
validation_data_gen = ImageDataGenerator(rescale=1. / 255)

# Preprocess all training images
train_generator = train_data_gen.flow_from_directory(
    'rps_game/rps-train-set',
    target_size=(300, 300),
    batch_size=64,
    color_mode="grayscale",
    class_mode='categorical')

# Preprocess all validation images
validation_generator = validation_data_gen.flow_from_directory(
    'rps_game/rps-test-set',
    target_size=(300, 300),
    batch_size=64,
    color_mode="grayscale",
    class_mode='categorical')

# building the model
model = Sequential()
model.add(Conv2D(filters=64, kernel_size=(3, 3), strides=2, padding='same', activation='relu', input_shape=(300, 300, 1)))
model.add(MaxPooling2D(pool_size=(3, 3), strides=2))
# model.add(Dropout(0.2))

model.add(Conv2D(filters=64, kernel_size=(3, 3), strides=2, padding='same', activation='relu'))
model.add(MaxPooling2D(pool_size=(3, 3), strides=2))
# model.add(BatchNormalization())
model.add(Dropout(0.2))

model.add(Conv2D(filters=64, kernel_size=(3, 3), strides=2, padding='same', activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2), strides=2))
model.add(Dropout(0.2))

# model.add(Conv2D(filters=64, kernel_size=(3, 3), strides=2, padding='same', activation='relu'))
# model.add(MaxPooling2D(pool_size=(2, 2), strides=2))
# model.add(BatchNormalization())
# model.add(Dropout(0.2))

model.add(Flatten())
model.add(Dense(64, activation='relu', kernel_regularizer=l2(0.01)))
# model.add(Dense(64, activation='relu', kernel_regularizer=l2(0.01)))
# model.add(Dense(64, activation='relu', kernel_regularizer=l2(0.01)))
model.add(Dense(3, activation='softmax'))

# compiling the model
# categorical_crossentropy is best for image classifiaction involving one-hot encoded vector
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# training the model
early_stopping = EarlyStopping(patience=5, monitor='val_loss', mode='min', restore_best_weights=True)
history = model.fit(train_generator, steps_per_epoch=train_generator.samples // 128, epochs=10,
                    validation_data=validation_generator,
                    validation_steps=validation_generator.samples // 128,
                    callbacks=[early_stopping])

model.save_weights("rps_model_direct.h5")
# saving the model as a JSON file
# model_json = model.to_json()
# with open("model.json", mode='w') as json:
#     json.write(model_json)

# load_weights did not work properly
# from keras.models import model_from_json
# json_file = open('model.json', 'r')
# loaded_model_json = json_file.read()
# json_file.close()
# model_json = model_from_json(loaded_model_json)
# # # save trained model weight in .h5 file
# model_json.load_weights('model.h5')

# applying another method for converting to h5 file
# Load the JSON file
# with open('model.json', 'r') as json_file:
#     data = json.load(json_file)

# Convert the JSON data to numpy arrays (or any other appropriate format)
# Here, we assume the data is a dictionary with key-value pairs
# # where the values are lists or arrays
# converted_data = {}
# for key, value in data.items():
#     if isinstance(value, list):
#         converted_data[key] = np.array(value)
#     else:
#         # Convert the problematic data type to a compatible format
#         converted_data[key] = np.array([value], dtype='S')  # Use 'S' for strings
#
#
# # Save the converted data to an h5 file
# with h5py.File('rps_model.h5', 'w') as h5_file:
#     for key, value in converted_data.items():
#         h5_file.create_dataset(key, data=value)