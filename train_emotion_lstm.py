import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, SpatialDropout1D
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# 1. Load and Preprocess Data
print("Loading data...")
try:
    # Load only first 20k rows for efficiency and 'less usage' as requested
    df = pd.read_csv('emotion_sentimen_dataset.csv', nrows=20000) 
except Exception as e:
    print(f"Error loading data: {e}")
    exit()

print(f"Data shape: {df.shape}")
df = df[['text', 'Emotion']]
df = df.dropna()

print("Unique emotions:", df['Emotion'].unique())

# Tokenization
print("Tokenizing text...")
MAX_NB_WORDS = 20000
MAX_SEQUENCE_LENGTH = 100 # Reduced for faster processing
EMBEDDING_DIM = 100

tokenizer = Tokenizer(num_words=MAX_NB_WORDS, filters='!"#$%&()*+,-./:;<=>?@[\]^_`{|}~', lower=True)
tokenizer.fit_on_texts(df['text'].values)
word_index = tokenizer.word_index
print('Found %s unique tokens.' % len(word_index))

X = tokenizer.texts_to_sequences(df['text'].values)
X = pad_sequences(X, maxlen=MAX_SEQUENCE_LENGTH)

# Label Encoding
print("Encoding labels...")
le = LabelEncoder()
Y = le.fit_transform(df['Emotion'])
Y = to_categorical(Y)
labels = le.classes_
print("Labels:", labels)

# Save tokenizer and label encoder classes
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

with open('label_encoder_classes.npy', 'wb') as f:
    np.save(f, le.classes_)

# Split data
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.20, random_state=42)

# 2. Build LSTM Model
print("Building model...")
model = Sequential()
model.add(Embedding(MAX_NB_WORDS, EMBEDDING_DIM, input_length=X.shape[1]))
model.add(SpatialDropout1D(0.2))
model.add(LSTM(64, dropout=0.2, recurrent_dropout=0.2)) # Reduced units for speed
model.add(Dense(len(labels), activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
print(model.summary())

# 3. Train Model
print("Training model...")
epochs = 5 # Increased slightly to compensate for smaller dataset, but still fast
batch_size = 32

history = model.fit(X_train, Y_train, epochs=epochs, batch_size=batch_size, validation_data=(X_test, Y_test), verbose=1)

# 4. Evaluate and Save
print("Evaluating model...")
score, acc = model.evaluate(X_test, Y_test, verbose=2, batch_size=batch_size)
print("Test score:", score)
print("Test accuracy:", acc)

print("Saving model...")
model.save('emotion_model.h5')
print("Model saved as emotion_model.h5")
