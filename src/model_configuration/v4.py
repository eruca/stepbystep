from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim


def configuration(lr: float = 0.1, seed: int = 42) -> Tuple[nn.Module, optim.Optimizer, nn.Module]:
    torch.manual_seed(seed=seed)

    model = nn.Sequential(nn.Linear(1, 1))

    optimizer = optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss(reduction='mean')

    return model, optimizer, loss_fn
