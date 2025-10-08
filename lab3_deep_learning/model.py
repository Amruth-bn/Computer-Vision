import torch
import torch.nn as nn
from typing import List, Dict


class MNISTClassifier(nn.Module):
    def __init__(self, n_hidden_layers: int, nclasses: int = 10, imsize: int = 28, bn: bool = True):
        """
        Constructor of class MNISTClassifier

        :param n_hidden_layers: number of neurons in the hidden layer
        :param nclasses: number of classes of images in MNIST dataset
        :param imsize: size ( = height = width) of an image in MNIST dataset
        :param bn: to use BatchNorm layer or not
        """
        super(MNISTClassifier, self).__init__()

        # Define the Multi-Layer Perceptron (MLP) model
        layers = [
            nn.Linear(imsize * imsize, n_hidden_layers)  # Input layer: 784 -> Hidden Layer
        ]

        if bn:
            layers.append(nn.BatchNorm1d(n_hidden_layers))  # Optional BatchNorm

        layers.append(nn.ReLU())  # Activation function
        layers.append(nn.Linear(n_hidden_layers, nclasses))  # Hidden -> Output layer (10 classes)

        self.net = nn.Sequential(*layers)  # Define MLP
        
        # Define Cross-Entropy loss function
        self.loss_fn = torch.nn.functional.cross_entropy

    def forward(self, data_dict: Dict):
        """
        Defines the forward pass of the model.

        :param data_dict: {
            'image': torch.Tensor, shape (N, 784), a batch of FLATTENED images,
            'label': torch.Tensor, shape (N), a batch of labels
        }
        :return: {
            'loss': float
            'cls': predicted class for each image in the batch (only in EVAL mode)
            'prob': probability of predicted class for each image in the batch (only in EVAL mode)
        }
        """
        logits = self.net(data_dict['image'])  # Output logits of shape (N, 10)

        ret_dict = dict()
        if self.training:
            loss = self.loss_fn(logits, data_dict['label'])  # Compute cross-entropy loss
            ret_dict = {'loss': loss}
        else:
            cls, prob = self.decode_prediction(logits)  # Decode class probabilities
            ret_dict = {'cls': cls, 'prob': prob, 'logits': logits}

        return ret_dict

    @staticmethod
    def decode_prediction(logits: torch.Tensor):
        """
        Decodes logits into predicted class and associated probability.

        :param logits: (N, 10) - predicted logits for each image in the batch
        :return:
            * cls: (N) - predicted class index
            * prob: (N) - probability of predicted class
        """
        probabilities = torch.softmax(logits, dim=1)  # Convert logits to probabilities
        cls = torch.argmax(probabilities, dim=1)  # Pick the class with highest probability
        prob = torch.max(probabilities, dim=1).values  # Get probability of predicted class

        return cls, prob
