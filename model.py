import torch.nn as nn

class VideoCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(VideoCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(8 * 8 * 64 * 64, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
