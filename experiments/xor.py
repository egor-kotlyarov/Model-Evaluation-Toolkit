import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(42)
models = {
    "A": nn.Sequential(
        nn.Linear(2, 128),
        nn.Linear(128, 256),
        nn.Linear(256, 128),
        nn.Linear(128, 1)
    ),
    "B": nn.Sequential(
        nn.Linear(2, 1)
    ),
    "C": nn.Sequential(
        nn.Linear(2, 128),
        nn.ReLU(),
        nn.Linear(128, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 1)
    ),
    "D": nn.Sequential(
        nn.Linear(2, 2),
        nn.ReLU(),
        nn.Linear(2, 1)
    )
}

def mae(y_pred, y_true):
    return torch.mean(abs(y_pred - y_true))
def mse(y_pred, y_true):
    return torch.mean((y_pred - y_true) ** 2)

'''
for key, model in models.items():
    y_pred = model(X)
    print(f"{key} | MAE: {mae(y_pred, Y):.6f} | MSE: {mse(y_pred, Y):.6f}")
'''


def train(model, X, Y, epochs=1000, lr=0.01):
    history = []
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for i in range(epochs):
        optimizer.zero_grad()
        y_pred = model(X)
        loss = mse(y_pred, Y)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    with torch.no_grad():
        y_pred = model(X)
        loss = mse(y_pred, Y)
        history.append(loss.item())
    return loss, history

if __name__ == "__main__":
    history = {}

    X = torch.tensor([[1, 1], [1, 0], [0, 1], [0, 0]], dtype=torch.float32)
    Y = torch.tensor([0, 1, 1, 0], dtype=torch.float32).unsqueeze(1)
    epochs = 1000
    for key, model in models.items():
        loss, losses = train(model, X, Y, epochs)
        print(f"{key} MSE | {loss:.4f}")
        history[key] = losses

    x = torch.arange(epochs + 1)

    plt.title("XOR: Training Convergence")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.grid(alpha=0.3)
    plt.legend()

    for key, h in history.items():
        plt.plot(x, history[key], label=f"Model {key}")

    plt.legend()
    plt.yscale("log")
    plt.savefig("results/xor/convergence.png", dpi=300, bbox_inches="tight")
    plt.show()