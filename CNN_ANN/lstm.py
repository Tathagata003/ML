import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

import matplotlib.pyplot as plt

import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, LSTM

df = pd.read_csv('temp.csv')

df['Timestamp'] = df['Timestamp'].str.replace('T0000', '')

# Convert the 'date' column to datetime type
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
print(df.head())

scaler = MinMaxScaler()
df['mean_temp_scaled'] = scaler.fit_transform(df['Mean'].values.reshape((-1, 1)))

# Split the dataset into training and testing sets
# 4:5 is given to split the ['mean_temp_saled'] column
train_size = int(len(df) * 0.8)
train_df = df.iloc[0:train_size, 4:5]
test_df = df.iloc[train_size + 1: len(df), 4:5]

# print(train_df.head(), test_df.head())

# Function to create input sequences and corresponding output values
def create_sequences(data, seq_len=10):
    X, y = [], []
    for i in range(len(data) - seq_len-1):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X), np.array(y)


# Define the sequence length (number of time steps to look back)

# Create training sequences and corresponding outputs
X_train, y_train = create_sequences(train_df['mean_temp_scaled'].values)

# Create testing sequences and corresponding outputs
X_test, y_test = create_sequences(test_df['mean_temp_scaled'].values)
# print(y_test)

# Define the LSTM model
model = Sequential()
model.add(LSTM(1024, return_sequences=False, input_shape=(X_train.shape[1], 1)))
# model.add(LSTM(100, return_sequences=False))
model.add(Dense(1024, activation='linear'))
# model.add(Dense(1024, activation='sigmoid'))
model.add(Dense(1024, activation='linear'))
model.add(Dense(1, activation='linear'))
model.compile(loss='mean_squared_error', optimizer='adam')

# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32)

# Predict using the trained model
predictions = model.predict(X_test)

# Inverse transform the scaled predictions
predictions = scaler.inverse_transform(predictions)
predictions.reshape(predictions.shape[0], 1)
# Print the predicted values
print(f'Predictions:', predictions)
y_test = np.array(y_test)
y_test = y_test.reshape(-1, 1)
y_test = scaler.inverse_transform(y_test)
print('Real values', y_test)
# testScore = np.sqrt(mean_suare_error(y_test[0:1, 0], predictions[:, 0]))
# print("test score: %.2f", testScore)
plt.subplot(1, 2, 1)
plt.plot(predictions)
plt.title('predicted curve')

plt.subplot(1, 2, 2)
plt.plot(y_test)
plt.title('real curve')
plt.savefig('predict_temp.png')
plt.show()

# print(y_pred, y_pred.shape, X_test.shape, y_test.shape)

