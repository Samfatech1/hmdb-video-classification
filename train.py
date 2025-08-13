import os
import torch
from decord import VideoReader, cpu
from torch.utils.data import TensorDataset, random_split, DataLoader
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
from model import VideoCNN

# Dataset path
data_dir = "C:/Users/USER/Documents/data/HMDB51_LITE"

# Class mapping
classes = sorted(os.listdir(data_dir))
class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

# Load videos
videos, labels = [], []
for cls in classes:
    class_path = os.path.join(data_dir, cls)
    for filename in os.listdir(class_path):
        if filename.endswith(".avi"):
            path = os.path.join(class_path, filename)
            vr = VideoReader(path, ctx=cpu(0))
            frames = vr.get_batch(range(0, min(len(vr), 16)))
            frames = torch.from_numpy(frames.asnumpy()).permute(3, 0, 1, 2).float() / 255.0
            frames = F.interpolate(frames, size=(128, 128))
            videos.append(frames)
            labels.append(class_to_idx[cls])

# Convert to tensors
X = torch.stack(videos)  # (N, T, C, H, W)
y = torch.tensor(labels)

# Save tensors for later testing
os.makedirs("saved_model", exist_ok=True)
torch.save(X, "saved_model/X_tensor.pt")
torch.save(y, "saved_model/y_tensor.pt")

# Create dataset & dataloaders
dataset = TensorDataset(X, y)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

# Model, optimizer, loss
model = VideoCNN(num_classes=len(classes))
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# Training loop
num_epochs = 5
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for video, labels in train_loader:
        outputs = model(video)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss / len(train_loader):.4f}")

# Save trained model
torch.save(model.state_dict(), "saved_model/hmdb_model.pth")
