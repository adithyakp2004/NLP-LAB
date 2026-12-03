
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

(x_train, _), (x_test, _) = mnist.load_data()

x_train = x_train.reshape(-1, 784) / 255.0
x_test = x_test.reshape(-1, 784) / 255.0

inp = Input(shape=(784,))
enc = Dense(128, activation='relu')(inp)
enc = Dense(32, activation='relu')(enc)

dec = Dense(128, activation='relu')(enc)
out = Dense(784, activation='sigmoid')(dec)

autoencoder = Model(inp, out)
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

autoencoder.fit(x_train, x_train, epochs=5, batch_size=256,
                validation_data=(x_test, x_test), verbose=1)

reconstructed = autoencoder.predict(x_test[:10])

plt.figure(figsize=(12, 4))
for i in range(5):
    plt.subplot(2, 5, i+1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title("Original")
    plt.axis('off')

    plt.subplot(2, 5, i+6)
    plt.imshow(reconstructed[i].reshape(28, 28), cmap='gray')
    plt.title("Reconstructed")
    plt.axis('off')

plt.show()
