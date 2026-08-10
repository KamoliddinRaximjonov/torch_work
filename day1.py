import torch
import torch.nn as nn


class ModelL(nn.Module):

    def __init__(self):
        super(ModelL, self).__init__()

        self.c1 = nn.Linear(10, 100)
        self.r = nn.ReLU()
        self.c2 = nn.Linear(100, 1)

    def forward(self, k):
        k = self.c1(k)
        k = self.r(k)
        k = self.c2(k)

        return k


modelM = ModelL()

k = torch.randn(10, 10)

print(modelM(k))