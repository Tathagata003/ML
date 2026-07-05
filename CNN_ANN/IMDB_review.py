import pandas as pd

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

import tensorflow as tf
from keras.models import Sequential
from keras.layers import Flatten, Dense, LSTM, Bidirectional, Embedding

# Load the IMDb dataset from CSV
df = pd.read_csv('D:\python\ML\CNN_ANN\IMDB Dataset.csv\IMDB Dataset.csv')

# Download stopwords
nltk.download('stopwords')

# Tokenization and removing stopwords
stop_words = set(stopwords.words('english'))

df['tokens'] = df['review'].apply(lambda x: [word for word in word_tokenize(x.lower()) if word.isalpha() and word not in stop_words])

# Convert tokens back to text
df['processed_text'] = df['tokens'].apply(lambda x: ' '.join(x))

# Tokenize the text
tokenizer = Tokenizer()
tokenizer.fit_on_texts(df['processed_text'])
sequences = tokenizer.texts_to_sequences(df['processed_text'])

# Padding the sequences
max_sequence_length = 100  # Define the maximum sequence length
padded_sequences = pad_sequences(sequences, maxlen=max_sequence_length)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(padded_sequences, df[''], test_size=0.2, random_state=0)

# Build the LSTM model
embedding_dim = 100  # Define the dimensionality of the word embeddings
num_classes = 2  # Define the number of classes
vocab_size = len(tokenizer.word_index) + 1  # Define the vocabulary size

model = Sequential()
model.add(Embedding(vocab_size, embedding_dim, input_length=max_sequence_length))
model.add(LSTM(128))
model.add(Dense(num_classes, activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=64)

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Loss:", loss)
print("Test Accuracy:", accuracy)