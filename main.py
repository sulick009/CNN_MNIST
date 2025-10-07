import torch
import pygame
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


class CNN(torch.nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = torch.nn.Conv2d(1, 32, 3, 1)
        self.bn1 = torch.nn.BatchNorm2d(32)
        self.conv2 = torch.nn.Conv2d(32, 64, 3, 1)
        self.bn2 = torch.nn.BatchNorm2d(64)
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.dropout = torch.nn.Dropout(0.3)
        self.fc1 = torch.nn.Linear(64 * 12 * 12, 128)
        self.fc2 = torch.nn.Linear(128, 10)

    def forward(self, x):
        x = torch.nn.functional.relu(self.bn1(self.conv1(x)))
        x = self.pool(torch.nn.functional.relu(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        x = torch.nn.functional.relu(self.fc1(self.dropout(x)))
        x = self.fc2(x)
        return torch.nn.functional.log_softmax(x, dim=1)

train_transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.1,0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.MNIST(root='./data', train=True, transform=train_transform, download=True)
test_dataset  = datasets.MNIST(root='./data', train=False, transform=test_transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=1000, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)

try:
    model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
    print("Модель загружена.")
except:
    print("Файл с моделью не найден, модель будет обучена с нуля.")

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

def model_predict(image):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(image).float().permute(0, 3, 1, 2).to(device)
        output = model(x)
        probs = torch.exp(output)
        conf, pred_idx = torch.max(probs, dim=1)
        return int(pred_idx.item()), float(conf.item())

def test():
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    print(f'Test Accuracy: {correct/len(test_loader.dataset)*100:.2f}%')

def train(epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = torch.nn.functional.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 100 == 0:
            print(f'Epoch {epoch} [{batch_idx*len(data)}/{len(train_loader.dataset)}] Loss: {loss.item():.4f}')

def run_drawing_app():
    PIXEL_SIZE = 14
    GRID_SIZE = 28
    DRAW_AREA_SIZE = GRID_SIZE * PIXEL_SIZE
    RIGHT_PANEL_WIDTH = 200
    WINDOW_WIDTH = DRAW_AREA_SIZE + RIGHT_PANEL_WIDTH
    WINDOW_HEIGHT = DRAW_AREA_SIZE

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Рисовалка 28x28 + Предсказание")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 48)
    small_font = pygame.font.SysFont(None, 36)

    image = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    drawing = False
    erasing = False
    running = True

    prediction = "-"
    confidence = 0.0

    button_rect = pygame.Rect(DRAW_AREA_SIZE + 30, 250, 140, 50)

    def draw_grid():
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                color = (255, 255, 255) if image[y, x] == 0 else (0, 0, 0)
                pygame.draw.rect(screen, color, (x * PIXEL_SIZE, y * PIXEL_SIZE, PIXEL_SIZE, PIXEL_SIZE))

    def draw_result_panel():
        pygame.draw.rect(screen, (230, 230, 230), (DRAW_AREA_SIZE, 0, RIGHT_PANEL_WIDTH, WINDOW_HEIGHT))
        label = font.render("Цифра:", True, (0, 0, 0))
        screen.blit(label, (DRAW_AREA_SIZE + 20, 40))
        result = font.render(str(prediction), True, (0, 128, 0))
        screen.blit(result, (DRAW_AREA_SIZE + 80, 100))
        if prediction != "-":
            conf = font.render(f"{int(confidence * 100)}%", True, (50, 50, 50))
            screen.blit(conf, (DRAW_AREA_SIZE + 60, 160))
        pygame.draw.rect(screen, (180, 0, 0), button_rect)
        text = small_font.render("Стереть", True, (255, 255, 255))
        text_rect = text.get_rect(center=button_rect.center)
        screen.blit(text, text_rect)

    while running:
        screen.fill((255, 255, 255))
        draw_grid()
        draw_result_panel()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = pygame.mouse.get_pos()
                if event.button == 1:
                    if button_rect.collidepoint(mx, my):
                        image[:] = 0
                    elif mx < DRAW_AREA_SIZE:
                        drawing = True
                elif event.button == 3 and mx < DRAW_AREA_SIZE:
                    erasing = True
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    drawing = False
                elif event.button == 3:
                    erasing = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                image[:] = 0

        if drawing or erasing:
            mx, my = pygame.mouse.get_pos()
            if mx < DRAW_AREA_SIZE:
                grid_x = mx // PIXEL_SIZE
                grid_y = my // PIXEL_SIZE
                for dx in range(2):
                    for dy in range(2):
                        nx, ny = grid_x + dx, grid_y + dy
                        if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE:
                            image[ny, nx] = 0 if erasing else 255

        normalized = np.array(image, dtype=np.float32) / 255.0
        normalized = (normalized - 0.5) / 0.5
        normalized = normalized[np.newaxis, :, :, np.newaxis]
        prediction, confidence = model_predict(normalized)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

def training_loop():
    for epoch in range(10):
        train(epoch)
        test()

run_drawing_app()