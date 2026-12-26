# Import necessary libraries
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
try:
    from .cnn_model_original import CNN
except ImportError:
    from cnn_model_original import CNN
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "datasets"

# Define a function to load your validation data
def get_validation_data(batch_size):
    # Define the transformations
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # Load validation data
    validation_data = datasets.ImageFolder(root=str(DATASET_ROOT / "validation"), transform=transform)
    validation_data_loader = torch.utils.data.DataLoader(
        validation_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8
    )
    return validation_data_loader, validation_data.classes

# Function to predict a single image
def predict_single_image(model, image_path, class_labels):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    image = Image.open(image_path)
    image = transform(image)
    image = image.unsqueeze(0)  # Add batch dimension
    image = image.to(model.device)
    model.eval()
    with torch.no_grad():
        output = model(image)
        prediction = F.softmax(output, dim=1)
        predicted_class = torch.argmax(prediction, dim=1).item()
    predicted_label = class_labels[predicted_class]
    return predicted_label

# Function to visualize the prediction
def visualize_prediction(image_path, predicted_label):
    image = Image.open(image_path)
    plt.imshow(image, cmap='gray')
    plt.title(f"Predicted: {predicted_label}")
    plt.axis('off')
    plt.show()

# Main function
if __name__ == '__main__':
    # Parameters
    lr = 0.001
    batch_size = 128
    epochs = 10  # The number of epochs you used during training

    # Initialize the network
    network = CNN(lr=lr, batch_size=batch_size)

    # Load the trained model weights
    weights_path = PROJECT_ROOT / "models" / "CNN-weights-1.pt"
    network.load_state_dict(torch.load(weights_path, map_location=network.device))

    # Prepare the validation data with your handwritten symbols
    network.test_data_loader, class_labels = get_validation_data(batch_size)

    # Run the test method to evaluate the model on your handwritten symbols
    network._test()

    # Predict images
    # Initialize counters for correct predictions and total predictions
    correct_predictions = 0
    total_predictions = 0

    # Provide the path to your handwritten image
    image_folder = PROJECT_ROOT / "validation_image"
    image_files = [os.path.join(image_folder, img) for img in os.listdir(image_folder) if
                   img.endswith(('.png', '.jpg', '.jpeg'))]

    for image_path in image_files:
        # Extract the true label from the filename
        true_label = os.path.basename(image_path).split('_')[1].split('.')[0]
        # Make a prediction
        predicted_label = predict_single_image(network, image_path, class_labels)

        # Compare the predicted label with the true label
        if predicted_label == true_label:
            correct_predictions += 1
        total_predictions += 1

        print(f"The model predicts the image '{os.path.basename(image_path)}' as: {predicted_label}")

        # Visualize the prediction
        visualize_prediction(image_path, predicted_label)

    # Calculate and print the accuracy
    accuracy = (correct_predictions / total_predictions) * 100
    print(f"\nCorrect predictions: {correct_predictions}/{total_predictions}")
    print(f"Accuracy: {accuracy:.2f}%")