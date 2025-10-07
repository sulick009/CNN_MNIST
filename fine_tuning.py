import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from CNN_utils import CNN
import pandas as pd
import os


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 16
num_epochs = 300
learning_rate = 1e-4
image_size = 28 

class CustomMNISTDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.data = pd.read_csv(csv_file, header=None, names=['filename','label'])
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, self.data.iloc[idx, 0])
        image = Image.open(img_name).convert('L')
        label = int(self.data.iloc[idx, 1])
        if self.transform:
            image = self.transform(image)
        return image, label

transform = transforms.Compose([
    transforms.Resize((28,28)),
    transforms.RandomAffine(
        degrees=20,
        translate=(0.2,0.2),
        scale=(0.8,1.2)
    ),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = CustomMNISTDataset(csv_file="custom_dataset/labels.csv", root_dir="custom_dataset/images", transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

model = CNN().to(device)
model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
criterion = torch.nn.NLLLoss()

model.train()
for epoch in range(num_epochs):
    total_loss = 0
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(dataloader):.4f}")

torch.save(model.state_dict(), "mnist_cnn.pth")
print("Fine-tuning завершён, веса сохранены в mnist_cnn.pth")
