# machine-learning-number-classifier
A simple machine learning program to classify handwritten numbers in an image.

We train a simple neural network with the scikit-learn library on the MNIST-784 Dataset.
The dataset contains labled 28x28 pixel images of handwritten digits. We train the model on a random two thirds of the data set and test it on the other third.

With a simple MLPClassifier with just two hidden layers with 64 and 32 neurons we achieve a accuracy of 96.1%.




![Diagram](./Figure_1.png)
