import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ===============================
# Step 1: Configurations
# ===============================
DATA_DIR = "data"   # change path if needed
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# Step 2: Data Preparation
# ===============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

train_data = datasets.ImageFolder(root=f"{DATA_DIR}/train", transform=transform)
test_data  = datasets.ImageFolder(root=f"{DATA_DIR}/test", transform=transform)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

print(f"✅ Classes: {train_data.classes}")

# ===============================
# Step 3: Load VGG19 (Transfer Learning)
# ===============================
vgg19 = models.vgg19(pretrained=True)

# Freeze convolutional layers
for param in vgg19.features.parameters():
    param.requires_grad = False

# Replace classifier output with dataset-specific classes
num_classes = len(train_data.classes)
vgg19.classifier[6] = nn.Linear(4096, num_classes)

vgg19 = vgg19.to(DEVICE)

# ===============================
# Step 4: Loss & Optimizer
# ===============================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(vgg19.classifier.parameters(), lr=LEARNING_RATE)

# ===============================
# Step 5: Training Loop
# ===============================
for epoch in range(EPOCHS):
    vgg19.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = vgg19(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    train_acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {running_loss/len(train_loader):.4f}, "
          f"Accuracy: {train_acc:.2f}%")

# ===============================
# Step 6: Evaluation on Test Data
# ===============================
vgg19.eval()
correct, total = 0, 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = vgg19(images)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

print(f"🎯 Final Test Accuracy: {100*correct/total:.2f}%")
