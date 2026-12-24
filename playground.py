import torch
import torch.nn as nn


model = nn.Sequential(
    nn.Linear(2, 4)
)

num = 0
for name, param in model.named_parameters():
    num += param.numel()
    print(name, param.shape, param.numel())

print(num)