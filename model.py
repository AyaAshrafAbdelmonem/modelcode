from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import LabelEncoder
import numpy as np
import pickle
X = np.load("X.npy")
y = np.load("y.npy")
print("Shape:", X.shape) 
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
model = Sequential()
model.add(LSTM(64, input_shape=(30, 126)))  
model.add(Dense(len(np.unique(y_encoded)), activation='softmax'))

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(X, y_encoded, epochs=20, batch_size=20)
model.save("projectmodel1.h5")

with open("encoder.pkl1", "wb") as f:
    pickle.dump(encoder, f)