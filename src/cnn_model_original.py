import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "datasets"

class CNN(nn.Module):
    def __init__(self, lr=0.001, batch_size=128, num_classes=None):
        super(CNN, self).__init__()
        self.lr = lr
        self.batch_size = batch_size
        self.num_classes = num_classes  # Will be set after loading data
        self.loss_history = []
        self.acc_history = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load data to get the number of classes
        self.get_data()

        # CNN layers
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, 3)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 32, 3)
        self.bn3 = nn.BatchNorm2d(32)
        self.maxpool1 = nn.MaxPool2d(2)
        self.conv4 = nn.Conv2d(32, 64, 3)
        self.bn4 = nn.BatchNorm2d(64)
        self.conv5 = nn.Conv2d(64, 64, 3)
        self.bn5 = nn.BatchNorm2d(64)
        self.conv6 = nn.Conv2d(64, 64, 3)
        self.bn6 = nn.BatchNorm2d(64)
        self.maxpool2 = nn.MaxPool2d(2)

        # Calculate input dimensions
        input_dims = self.calc_input_dims()

        # Fully connected layer
        self.fc1 = nn.Linear(input_dims, self.num_classes)

        self.optimizer = optim.Adam(self.parameters(), lr=self.lr)
        self.loss = nn.CrossEntropyLoss()
        self.to(self.device)

    def calc_input_dims(self):
        batch_data = torch.zeros((1, 1, 28, 28))
        batch_data = self.conv1(batch_data)
        batch_data = self.conv2(batch_data)
        batch_data = self.conv3(batch_data)
        batch_data = self.maxpool1(batch_data)
        batch_data = self.conv4(batch_data)
        batch_data = self.conv5(batch_data)
        batch_data = self.conv6(batch_data)
        batch_data = self.maxpool2(batch_data)
        return int(np.prod(batch_data.size()))

    def forward(self, batch_data):
        batch_data = batch_data.to(self.device)

        batch_data = self.conv1(batch_data)
        batch_data = self.bn1(batch_data)
        batch_data = F.relu(batch_data)

        batch_data = self.conv2(batch_data)
        batch_data = self.bn2(batch_data)
        batch_data = F.relu(batch_data)

        batch_data = self.conv3(batch_data)
        batch_data = self.bn3(batch_data)
        batch_data = F.relu(batch_data)

        batch_data = self.maxpool1(batch_data)

        batch_data = self.conv4(batch_data)
        batch_data = self.bn4(batch_data)
        batch_data = F.relu(batch_data)

        batch_data = self.conv5(batch_data)
        batch_data = self.bn5(batch_data)
        batch_data = F.relu(batch_data)

        batch_data = self.conv6(batch_data)
        batch_data = self.bn6(batch_data)
        batch_data = F.relu(batch_data)

        batch_data = self.maxpool2(batch_data)

        batch_data = batch_data.view(batch_data.size(0), -1)

        classes = self.fc1(batch_data)

        return classes

    def get_data(self):
        # Define the transformations
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        # Load training data
        train_data = datasets.ImageFolder(root=str(DATASET_ROOT / "train"), transform=transform)
        self.train_data_loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=8
        )

        # Load test data
        test_data = datasets.ImageFolder(root=str(DATASET_ROOT / "validation"), transform=transform)
        self.test_data_loader = torch.utils.data.DataLoader(
            test_data,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=8
        )

        # Update the number of classes based on your dataset
        self.num_classes = len(train_data.classes)
        print(f"Found {self.num_classes} classes: {train_data.classes}")

    def _train(self, epochs):
        self.train()
        for i in range(epochs):
            ep_loss = 0
            ep_acc = []
            for j, (input, label) in enumerate(self.train_data_loader):
                self.optimizer.zero_grad()
                label = label.to(self.device)
                prediction = self.forward(input)
                loss = self.loss(prediction, label)
                prediction = F.softmax(prediction, dim=1)
                classes = torch.argmax(prediction, dim=1)
                correct = (classes == label).float()
                acc = correct.sum() / len(correct)

                ep_acc.append(acc.item())
                self.acc_history.append(acc.item())
                ep_loss += loss.item()
                loss.backward()
                self.optimizer.step()
            print('Finish epoch', i, 'total loss %.3f' % ep_loss,
                  'accuracy %.3f' % np.mean(ep_acc))
            self.loss_history.append(ep_loss)

    def _test(self):
        self.eval()
        ep_loss = 0
        ep_acc = []
        with torch.no_grad():
            for j, (input, label) in enumerate(self.test_data_loader):
                label = label.to(self.device)
                prediction = self.forward(input)
                loss = self.loss(prediction, label)
                prediction = F.softmax(prediction, dim=1)
                classes = torch.argmax(prediction, dim=1)
                correct = (classes == label).float()
                acc = correct.sum() / len(correct)

                ep_acc.append(acc.item())
                ep_loss += loss.item()

        print('Test set total loss %.3f' % ep_loss,
              'accuracy %.3f' % np.mean(ep_acc))

if __name__ == '__main__':
    start = time.time()
    network = CNN(lr=0.001, batch_size=128)
    network._train(epochs=10)
    end = time.time()
    torch.save(network.state_dict(), str(PROJECT_ROOT / "models" / "CNN-weights-1.pt"))
    plt.plot(network.loss_history)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.show()
    plt.plot(network.acc_history)
    plt.title('Training Accuracy')
    plt.xlabel('Iteration')
    plt.ylabel('Accuracy')
    plt.show()
    print("It took {} seconds to train the network.".format(end - start))
    network._test()
