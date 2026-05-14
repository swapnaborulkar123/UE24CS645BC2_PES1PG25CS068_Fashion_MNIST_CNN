from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# Convert images into tensors
transform = transforms.ToTensor()

# Download training dataset
train_dataset = datasets.FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

# Download test dataset
test_dataset = datasets.FashionMNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

print("Training Images:", len(train_dataset))
print("Testing Images:", len(test_dataset))

# Display first image
image, label = train_dataset[0]

print("Label:", label)

plt.imshow(image.squeeze(), cmap='gray')
plt.title("Fashion MNIST Image")
plt.show()