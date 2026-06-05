import torch

# x = torch.tensor(2.0, requires_grad=True)

# a = x * x
# b = 3 * x
# c = a + b
# y = c + 1

# print("x:", x)
# print("a:", a)
# print("b:", b)
# print("c:", c)
# print("y:", y)

# print("\n--- graph info ---")
# print("x.requires_grad:", x.requires_grad)
# print("x.is_leaf:", x.is_leaf)
# print("x.grad_fn:", x.grad_fn)

# print("a.is_leaf:", a.is_leaf)
# print("a.grad_fn:", a.grad_fn)

# print("b.is_leaf:", b.is_leaf)
# print("b.grad_fn:", b.grad_fn)

# print("c.is_leaf:", c.is_leaf)
# print("c.grad_fn:", c.grad_fn)

# print("y.is_leaf:", y.is_leaf)
# print("y.grad_fn:", y.grad_fn)


# y.backward()
# print("x.grad:", x.grad)
# print("a.grad:", a.grad)
# print("b.grad:", b.grad)
# print("c.grad:", c.grad)

import torch
import torch.nn as nn

torch.manual_seed(0)

model = nn.Sequential(
    nn.Linear(2, 4),
    nn.ReLU(),
    nn.Linear(4, 1)
)

x = torch.tensor([[1.0, 2.0]], requires_grad=True)
target = torch.tensor([[1.0]])

pred = model(x)
loss_fn = nn.MSELoss()
loss = loss_fn(pred, target)

print("pred:", pred)
print("loss:", loss)

print("\n--- tensor info ---")
print("x.is_leaf:", x.is_leaf)
print("x.grad_fn:", x.grad_fn)

print("pred.is_leaf:", pred.is_leaf)
print("pred.grad_fn:", pred.grad_fn)

print("loss.is_leaf:", loss.is_leaf)
print("loss.grad_fn:", loss.grad_fn)

print("\n--- parameters ---")
for name, p in model.named_parameters():
    print(name, "requires_grad:", p.requires_grad, "is_leaf:", p.is_leaf, "grad_fn:", p.grad_fn)

loss.backward()

print("\n--- gradients after backward ---")
for name, p in model.named_parameters():
    print(name, "grad shape:", p.grad.shape)
    print(p.grad)