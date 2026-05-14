import numpy as np
from torchvision import datasets, transforms

from Layers import ConvLayer, MaxPool, Softmax

# Load dataset
transform = transforms.ToTensor()

train_dataset = datasets.FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

# Fashion MNIST Labels
labels = [
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle Boot"
]

# Get one image
image, label = train_dataset[0]

# Convert tensor to numpy
image = image.squeeze().numpy()

print("Original Image Shape:")
print(image.shape)

# CNN Layers
conv = ConvLayer(8, 3)
pool = MaxPool()

# After convolution:
# 28x28 -> 26x26x8
# After maxpool:
# 26x26x8 -> 13x13x8
softmax = Softmax(13 * 13 * 8, 10)

# -----------------------------
# Forward Pass
# -----------------------------

# Convolution
out = conv.forward(image)

print("\nAfter Convolution:")
print(out.shape)

# Max Pooling
out = pool.forward(out)

print("\nAfter MaxPool:")
print(out.shape)

# Softmax
out = softmax.forward(out)

print("\nSoftmax Output:")
print(out)

# Predicted class
predicted_class = np.argmax(out)

print("\nPredicted Class:")
print(predicted_class)

print("Predicted Label:")
print(labels[predicted_class])

# Actual label
print("\nActual Label:")
print(label)

print("Actual Class Name:")
print(labels[label])

# -----------------------------
# Loss Calculation
# -----------------------------

loss = -np.log(out[label])

print("\nCross Entropy Loss:")
print(loss)

# -----------------------------
# Accuracy
# -----------------------------

accuracy = 1 if predicted_class == label else 0

print("\nAccuracy:")
print(accuracy)