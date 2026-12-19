import torch
import torch.nn as nn


w = torch.tensor(2.0, requires_grad=True)

loss = (w - 3) ** 2

loss.backward()

print(w.grad)