from sklearn.datasets import fetch_openml
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np



# load the MNIST dataset
print("loading data")
mnist = fetch_openml('mnist_784', cache=True)
X = mnist.data
y = mnist.target
# split data into training and test data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33)



# tain the neural network

print("training model")
clf = MLPClassifier(solver='adam', alpha=1e-5, hidden_layer_sizes=(64, 32))

clf.fit(X_train, y_train)

# evaluate the neural network
print("evaluate model")
score = clf.score(X_test, y_test)
print(f"Accuracy score = {score}")


# visualize the predicitons

print("visualize predictions")
fig, ax = plt.subplots(5, 10)


n = int(np.sqrt(784))
prediction = clf.predict(X_test)
for i in range(5):
    for j in range(10):
        digit_image = X_test.iloc[(10*i)+j]
        ax[i,j].imshow(digit_image.to_numpy().reshape(n, n), cmap='binary')
        digit_image_prediction = prediction[(10*i)+j]
        correct_prediction = digit_image_prediction == y_test.iloc[(10*i)+j]
        color = 'green' if correct_prediction else 'red'
        ax[i,j].title.set_text(str(digit_image_prediction))
        ax[i,j].title.set_color(color)

plt.show()


