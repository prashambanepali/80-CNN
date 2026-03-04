import matplotlib.pyplot as plt

# Epoch numbers
epochs = list(range(1, 23))

# Training accuracy
train_acc = [
    0.4163, 0.4884, 0.5634, 0.6347, 0.6638,
    0.6832, 0.6978, 0.7138, 0.7258, 0.7443,
    0.7558, 0.7668, 0.7781, 0.8018, 0.8107,
    0.8181, 0.8235, 0.8393, 0.8476, 0.8523,
    0.8567, 0.8674
]

# Validation accuracy
val_acc = [
    0.4061, 0.2540, 0.5375, 0.5733, 0.6004,
    0.6440, 0.5510, 0.7064, 0.6485, 0.7479,
    0.6884, 0.7028, 0.6423, 0.7990, 0.7565,
    0.7762, 0.7827, 0.7967, 0.7977, 0.7968,
    0.7786, 0.7936
]

plt.figure(figsize=(10,6))

plt.plot(epochs, train_acc, marker='o')
plt.plot(epochs, val_acc, marker='o')

plt.title("Training and Validation Accuracy vs Epoch")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Training Accuracy", "Validation Accuracy"])
plt.grid(True)

plt.show()