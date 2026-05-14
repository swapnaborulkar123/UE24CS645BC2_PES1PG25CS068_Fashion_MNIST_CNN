import numpy as np
from Layers import ConvLayer, MaxPool, Softmax


# --------------------------------
# Sample Image
# --------------------------------

image = np.array([
    [1, 2, 3, 0, 1],
    [0, 1, 2, 3, 1],
    [1, 2, 1, 0, 0],
    [2, 1, 0, 1, 2],
    [1, 0, 2, 1, 1]
])

# Sample label
label = 1


# --------------------------------
# CNN Layers
# --------------------------------

# Convolution Layer
conv = ConvLayer(2, 3)

# MaxPool Layer
pool = MaxPool()

# Softmax Layer
# Pool output becomes (1,1,2)
# Flatten size = 2
softmax = Softmax(2, 3)


# --------------------------------
# Forward Function
# --------------------------------

def forward(image, label):

    # Convolution
    conv_output = conv.forward(image)

    print("Convolution Output Shape:")
    print(conv_output.shape)

    # Max Pooling
    pool_output = pool.forward(conv_output)

    print("\nMaxPool Output Shape:")
    print(pool_output.shape)

    # Softmax
    softmax_output = softmax.forward(pool_output)

    print("\nSoftmax Output:")
    print(softmax_output)

    # Loss
    loss = -np.log(softmax_output[label])

    # Prediction
    prediction = np.argmax(softmax_output)

    # Accuracy
    acc = 1 if prediction == label else 0

    print("\nPredicted Class:")
    print(prediction)

    print("\nActual Label:")
    print(label)

    print("\nCross Entropy Loss:")
    print(loss)

    print("\nAccuracy:")
    print(acc)

    return softmax_output, loss, acc


# --------------------------------
# Training Function
# --------------------------------

def train(image, label, learning_rate=0.005):

    # Forward pass
    out, loss, acc = forward(image, label)

    # Initial gradient
    gradient = np.zeros(3)

    gradient[label] = -1 / out[label]

    # Backpropagation
    softmax.backprop(gradient, learning_rate)

    print("\nBackpropagation Completed.")

    return loss, acc


# --------------------------------
# Evaluation Function
# --------------------------------

def evaluate(image, label):

    print("\nEvaluating Model...\n")

    out, loss, acc = forward(image, label)

    print("\nEvaluation Completed.")

    print("\nFinal Accuracy:")
    print(acc)


# --------------------------------
# Train Model
# --------------------------------

print("CNN Training Started...\n")

loss, acc = train(image, label)

print("\nTraining Completed.")


# --------------------------------
# Evaluate Model
# --------------------------------

evaluate(image, label)