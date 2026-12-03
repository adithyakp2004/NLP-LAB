
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

texts = [
    "this movie is excellent", "amazing acting and great story",
    "i loved this film", "fantastic and enjoyable movie",
    "this movie is terrible", "bad acting and boring story",
    "i hated this film", "poor and disappointing movie"
]

y = np.array([1,1,1,1,0,0,0,0])

X = TfidfVectorizer().fit_transform(texts).toarray()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = Sequential([
    Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy',
              metrics=['accuracy'])

model.fit(X_train, y_train, epochs=20, verbose=0)

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("Test Accuracy:", acc)
