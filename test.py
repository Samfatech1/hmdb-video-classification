import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from model import VideoCNN

# Load saved tensors
X = torch.load("saved_model/X_tensor.pt")
y = torch.load("saved_model/y_tensor.pt")

# Create dataset & dataloader
dataset = TensorDataset(X, y)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
_, test_dataset = random_split(dataset, [train_size, test_size])
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

# Load trained model
model = VideoCNN(num_classes=len(set(y.tolist())))
model.load_state_dict(torch.load("saved_model/hmdb_model.pth"))
model.eval()

# Evaluate
correct, total = 0, 0
with torch.no_grad():
    for video, label in test_loader:
        output = model(video)
        _, predicted = torch.max(output, 1)
        correct += (predicted == label).sum().item()
        total += label.size(0)

print(f"Accuracy = {100 * correct / total:.2f}%")
