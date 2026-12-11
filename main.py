import torch
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import math

from torch.utils.data import DataLoader



class TrashClassifierCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, 3)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 128, 3)
        self.bn4 = nn.BatchNorm2d(128)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(18432, 4)
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu(x)
        x = self.max_pool(x)
        # print(x.shape)
        # exit()
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def b_epoch(x):
    if len(x) < 3:
        return (" " * (3 - len(x))) + x
    else:
        return x

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    my_transforms = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
        #,transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])


    my_dataset = datasets.ImageFolder(root="dataset2", transform=my_transforms)
    my_loader = DataLoader(my_dataset, batch_size=16, shuffle=True)
    model = TrashClassifierCNN()
    model = model.to(device)
    criteria = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    Loss_A, accuracy = 0.0, 0.0

    for epochs in range(10000):
        for images, labels in my_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criteria(outputs, labels)
            Loss_A = float(loss.item())
            accuracy = math.exp(-Loss_A) * 100
            loss.backward()
            optimizer.step()
        print(f"Epoch:{b_epoch(x=str(epochs))}, Loss: {Loss_A:.7f}, Accuracy: {accuracy:.2f}%")


    torch.save(model.state_dict(), "Trash_CNN.pth")

