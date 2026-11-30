import torch
import torch.nn


class KatonCNN(torch.nn.Module):
    
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 16, kernel_size = 3, padding = 1)
        self.relu = torch.nn.ReLU()
        self.pool = torch.nn.MaxPool2d(kernel_size = 2)
        self.flatten = torch.nn.Flatten()
        self.fc = torch.nn.Linear(in_features = 65536, out_features = 7)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

model = KatonCNN()
x = torch.randn(1, 3, 128, 128)
output = model(x)
print(output.shape) 
    