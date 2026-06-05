import math
import random
import torch
import torch.nn as nn
import time

torch.set_default_dtype(torch.float64)


class SimpleMLP_Torch(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(3072, 100)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(100, 100)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(100, 10)

        self.init_like_value_version()

    def init_like_value_version(self):
        with torch.no_grad():
            self._init_linear(self.fc1, in_dim=3072)
            self._init_linear(self.fc2, in_dim=100)
            self._init_linear(self.fc3, in_dim=100)

    def _init_linear(self, layer, in_dim):
        scale = math.sqrt(2.0 / in_dim)

        for i in range(layer.out_features):
            for j in range(layer.in_features):
                layer.weight[i, j] = random.gauss(0.0, scale)

        for i in range(layer.out_features):
            layer.bias[i] = 0.0

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x


def manual_sgd_step(model, lr):
    with torch.no_grad():
        for p in model.parameters():
            p -= lr * p.grad


if __name__ == "__main__":
    random.seed(0)

    model = SimpleMLP_Torch()

    batch_size = 500
    lr = 1e-3

    x = torch.tensor(
        [
            [random.gauss(0.0, 1.0) for _ in range(3072)]
            for _ in range(batch_size)
        ],
        dtype=torch.float64
    )

    target = torch.zeros(batch_size, 10, dtype=torch.float64)
    target_class=random.randint(0, 9)
    for i in range(batch_size):
        target_class = 3
        target[i, target_class] = 1.0
    start=time.perf_counter()
    model.zero_grad()

    pred = model(x)

    loss = ((pred - target) ** 2).mean()

    loss.backward()

    manual_sgd_step(model, lr)

    manual_sgd_step(model, lr)
    end=time.perf_counter()
    print("time:", end - start, "seconds")