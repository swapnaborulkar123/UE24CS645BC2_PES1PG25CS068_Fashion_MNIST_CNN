import numpy as np
from torchvision import datasets, transforms

from Layers import ConvLayer, MaxPool, Softmax


# --------------------------------
# Load Dataset
# --------------------------------

transform = transforms.ToTensor()

train_dataset = datasets.FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)


# --------------------------------
# CNN Layers
# --------------------------------

conv = ConvLayer(8, 3)

pool = MaxPool()

softmax = Softmax(13 * 13 * 8, 10)


# --------------------------------
# Forward Function
# --------------------------------

def forward(image, label):

    # Normalize image
    image = image / 255 - 0.5

    # Forward pass
    out = conv.forward(image)

    out = pool.forward(out)

    out = softmax.forward(out)

    # Cross Entropy Loss
    loss = -np.log(out[label])

    # Accuracy
    acc = 1 if np.argmax(out) == label else 0

    return out, loss, acc


# --------------------------------
# Train Function
# --------------------------------

def train(image, label, learning_rate=0.005):

    # Forward pass
    out, loss, acc = forward(image, label)

    # Initial gradient
    gradient = np.zeros(10)

    gradient[label] = -1 / out[label]

    # Backpropagation
    softmax.backprop(gradient, learning_rate)

    return loss, acc


# --------------------------------
# Training Loop
# --------------------------------

print("CNN Training Started...\n")

for epoch in range(3):

    print(f"\nEpoch {epoch + 1}")

    loss = 0
    num_correct = 0

    # Train on first 1000 images
    for i in range(1000):

        # Get image and label
        image, label = train_dataset[i]

        # Convert tensor to numpy
        image = image.squeeze().numpy()

        # Train model
        l, acc = train(image, label)

        loss += l
        num_correct += acc

        # Print every 100 steps
        if (i + 1) % 100 == 0:

            print(
                f"Step: {i + 1} | "
                f"Average Loss: {loss / 100:.3f} | "
                f"Accuracy: {num_correct}%"
            )

            loss = 0
            num_correct = 0


print("\nTraining Completed.")