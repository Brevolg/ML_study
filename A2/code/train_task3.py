import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import copy
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

path = Path(__file__).resolve().parents[1]
if str(path) not in sys.path:
    sys.path.insert(0, str(path))

from submission_helper import save_task3_model

class AnomalyFinder(nn.Module):
    def __init__(self, mean, std, hidden_dim = 22):
        super().__init__()
        self.register_buffer('mean', torch.tensor(mean, dtype=torch.float32))
        self.register_buffer('std', torch.tensor(std, dtype=torch.float32))
        self.fc1 = nn.Linear(20, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

def best_f1_from_logits(logits, y_true):
    logits = np.asarray(logits).reshape(-1)
    y_true = np.asarray(y_true).astype(np.int64)
    order = np.argsort(logits)[::-1]
    y_sorted = y_true[order]
    tr_pos = np.cumsum(y_sorted == 1)
    false_pos = np.cumsum(y_sorted == 0)
    pos = int(tr_pos[-1])
    false_neg = pos - tr_pos
    denom = 2 * tr_pos + false_pos + false_neg
    f1 = np.where(denom > 0, 2 * tr_pos / denom, 0.0)
    indx_max_f1 = int(np.argmax(f1))
    best_threshold = float(logits[order][indx_max_f1])
    return float(f1[indx_max_f1]), best_threshold

class TrainResult:
    def __init__(self, model, best_epoch, best_f1):
        self.model = model
        self.best_epoch = best_epoch
        self.best_f1 = best_f1

def train_model(x_train, y_train, mean, std, seed, epochs=60, batch_size=128, lr=0.002,
                weight_decay=0.0001, pos_weight = 2.0, x_val=None, y_val=None):
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = AnomalyFinder(mean=mean, std=std)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))

    dataset = TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float().view(-1, 1))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    best_epoch = epochs
    best_f1 = -10000000
    best_state = copy.deepcopy(model.state_dict())

    if (x_val is not None) and (y_val is not None):
        x_val_t = torch.from_numpy(x_val).float()

    for i in range(1, epochs + 1):
        model.train()
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()

        if (x_val is not None) and (y_val is not None):
            model.eval()
            with torch.no_grad():
                val_logits = model(x_val_t).numpy().reshape(-1)
            val_f1, temp = best_f1_from_logits(val_logits, y_val)
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = i
                best_state = copy.deepcopy(model.state_dict())

    if (x_val is not None) and (y_val is not None):
        model.load_state_dict(best_state)
    else:
        best_f1 = float('nan')

    return TrainResult(model=model, best_epoch=best_epoch, best_f1=best_f1)

def choose_seed(x, y, seeds):
    x_fit, x_val, y_fit, y_val = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)

    mean = x_fit.mean(axis=0).astype(np.float32)
    std = x_fit.std(axis=0).astype(np.float32)
    std[std < 0.000001] = 1.0

    best_seed = None
    best_f1 = -1000000000
    best_epoch = None

    for i in seeds:
        result = train_model(x_train=x_fit, y_train=y_fit, mean=mean, std=std, seed=i, x_val=x_val, y_val=y_val)
        if result.best_f1 > best_f1:
            best_seed = i
            best_f1 = result.best_f1
            best_epoch = result.best_epoch

    print(f'{best_f1:.4f}')
    return int(best_seed), int(best_epoch)

def main():
    df = pd.read_csv(path / 'task3_train.csv')
    x = df.drop(columns=['anomaly']).values.astype(np.float32)
    y = df['anomaly'].values.astype(np.float32)

    chosen_seed, chosen_epochs = choose_seed(x, y, (0, 1, 2))

    full_mean = x.mean(axis=0).astype(np.float32)
    full_std = x.std(axis=0).astype(np.float32)
    full_std[full_std < 0.000001] = 1.0

    final = train_model(x_train=x, y_train=y, mean=full_mean, std=full_std, seed=chosen_seed, epochs=chosen_epochs, x_val=None, y_val=None)

    save_task3_model(final.model, str(path / 'task3_model.pkl'))

if __name__ == '__main__':
    main()