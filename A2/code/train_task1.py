import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(path))

from submission_helper import save_task1_model

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        gray = x[:, :, 4 :, 4 :].mean(dim=1)
        horisontal = (gray[:, :, 1:] - gray[:, :, :-1]).abs().mean(dim=(1, 2))
        vertical = (gray[:, 1:, :] - gray[:, :-1, :]).abs().mean(dim=(1, 2))
        diff = horisontal - vertical
        return torch.stack((-diff, diff), dim=1)

def acc(model, x, y):
    with torch.no_grad():
        pred = model(torch.from_numpy(x).float()).argmax(dim=1).numpy()
    return float((pred == y).mean())

def main():
    data = np.load(path / 'train_data.npz')
    x_train = data['X'].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    y_train = data['y'].astype(np.int64)

    classifier = Classifier()
    acrc = acc(classifier, x_train, y_train)
    print(f'{acrc:.4f}')

    save_task1_model(classifier, str(path / 'task1_model.pkl'))

if __name__ == '__main__':
    main()