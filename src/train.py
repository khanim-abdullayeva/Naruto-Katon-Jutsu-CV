import torch
import torch.nn as nn
import torch.optim as optim
from model import KatonCNN
from torch.utils.data import TensorDataset, DataLoader

model = KatonCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.001)

# Temporary test data (synthetic data, not real hand gesture images)
images = torch.randn(4, 3, 128, 128)
labels = torch.tensor([0, 1, 2, 3])

# Temporary DataLoader for testing the training loop
dataset = TensorDataset(images, labels)
train_loader = DataLoader(dataset, batch_size = 2, shuffle = True)

model.train()

for epoch in range(10):
    running_loss = 0
    for batch_images, batch_labels in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_images)
        loss = criterion(outputs, batch_labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch [{epoch + 1}/10], Average Loss: {running_loss / len(train_loader):.4f}")

model.eval()
with torch.no_grad():
    outputs = model(images)
    print(outputs.shape)
    print(torch.argmax(outputs, dim = 1))