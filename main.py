import os
import torch
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from torch.utils.data import DataLoader, random_split
from torchmetrics.classification import MulticlassAccuracy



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
        self.conv5 = nn.Conv2d(128, 256, 3)
        self.bn5 = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 512, 3)
        self.bn6 = nn.BatchNorm2d(512)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(512, 4)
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
        x = self.conv5(x)
        x = self.bn5(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.conv6(x)
        x = self.bn6(x)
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

def evaluate(model, loader, criteria, device, metric):
    model.eval()
    metric.reset()
    total_loss, total = 0.0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criteria(outputs, labels)
            total_loss += loss.item() * images.size(0)
            total += images.size(0)
            metric.update(outputs, labels)
    model.train()
    return total_loss / total, metric.compute().item() * 100


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transforms = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    full_train = datasets.ImageFolder(root="dataset2", transform=train_transforms)
    full_val = datasets.ImageFolder(root="dataset2", transform=val_transforms)

    val_size = max(1, int(len(full_train) * 0.2))
    train_size = len(full_train) - val_size

    train_dataset, _ = random_split(full_train, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    _, val_dataset = random_split(full_val, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    my_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    #простая проверка на пересечение
    #overlap = set(train_dataset.indices) & set(val_dataset.indices)
    #print(f"Общих картинок в train и val: {len(overlap)}")

    model = TrashClassifierCNN()

    if os.path.exists("Trash_CNN.pth"):
        try:
            model.load_state_dict(torch.load("Trash_CNN.pth", map_location=device))
            print("Loaded Trash_CNN.pth")
        except RuntimeError as e:
            print(f"Couldn't load Trash_CNN.pth, starting from scratch: {e}")

    model = model.to(device)
    criteria = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    num_classes = len(full_train.classes)
    train_acc_metric = MulticlassAccuracy(num_classes=num_classes).to(device)
    val_acc_metric = MulticlassAccuracy(num_classes=num_classes).to(device)

    best_val_acc = -1.0

    for epochs in range(10000):
        model.train()
        train_acc_metric.reset()
        train_loss = 0.0
        for images, labels in my_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criteria(outputs, labels)
            train_loss += loss.item() * images.size(0)
            train_acc_metric.update(outputs, labels)
            loss.backward()
            optimizer.step()
        train_loss /= len(train_dataset)
        train_acc = train_acc_metric.compute().item() * 100

        val_loss, val_acc = evaluate(model, val_loader, criteria, device, val_acc_metric)
        print(f"Epoch:{b_epoch(x=str(epochs))}, Train Loss: {train_loss:.7f}, Train Accuracy: {train_acc:.2f}%, Val Loss: {val_loss:.7f}, Val Accuracy: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "Trash_CNN.pth")
            print(f"  -> new best model saved (val accuracy: {best_val_acc:.2f}%)")

