import torch
import matplotlib.pyplot as plt

torch.manual_seed(42)

input_dim = 3
l1_dim = 4
l2_dim = 4
out_dim = 1

W1 = torch.randn(input_dim, l1_dim, requires_grad=True)
b1 = torch.zeros(1, l1_dim, requires_grad=True)

W2 = torch.randn(l1_dim, l2_dim, requires_grad=True)
b2 = torch.zeros(1, l2_dim, requires_grad=True)

W3 = torch.randn(l2_dim, out_dim, requires_grad=True)
b3 = torch.zeros(1, out_dim, requires_grad=True)


xs = torch.tensor([
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
])
ys = torch.tensor([1.0, -1.0, -1.0, 1.0])


hidden_layer_1 = torch.matmul(xs, W1) + b1
hidden_layer_1_activation = torch.tanh(hidden_layer_1)

hidden_layer_2 = torch.matmul(hidden_layer_1_activation, W2) + b2
hidden_layer_2_activation = torch.tanh(hidden_layer_2)

output_layer = torch.matmul(hidden_layer_2_activation, W3) + b3
output_layer = output_layer.squeeze(-1)

loss = torch.sum((output_layer - ys) ** 2)
loss.backward()

# Print results
print("Predicted outputs:\n", output_layer)
print("Expected outputs:\n", ys)
print("\nLoss:\n", loss.item())
print("\nGradients for W1 (first layer weights):\n", W1.grad)
print("\nGradients for W2 (second layer weights):\n", W2.grad)


# Training
# Set hyperparameters
lr = 0.01
epochs = 100


loss_arr = []

# The training loop
def forward(xs):
    hidden_layer_1 = torch.matmul(xs, W1) + b1
    hidden_layer_1_activation = torch.tanh(hidden_layer_1)

    hidden_layer_2 = torch.matmul(hidden_layer_1_activation, W2) + b2
    hidden_layer_2_activation = torch.tanh(hidden_layer_2)

    output_layer = torch.matmul(hidden_layer_2_activation, W3) + b3
    output_layer = output_layer.squeeze(-1)

    loss = torch.sum((output_layer - ys) ** 2)
    return loss, output_layer

print("\n-----------------------------Training---------------------------\n")
for epoch in range(epochs):
    W1.grad.zero_()
    b1.grad.zero_()
    W2.grad.zero_()
    b2.grad.zero_()
    W3.grad.zero_()
    b3.grad.zero_()

    loss, output_layer = forward(xs)
    loss.backward()

    with torch.no_grad():
        W1 -= lr * W1.grad
        b1 -= lr * b1.grad
        W2 -= lr * W2.grad
        b2 -= lr * b2.grad
        W3 -= lr * W3.grad
        b3 -= lr * b3.grad

    loss_arr.append(loss.item())
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")


print("\nFinal Predicted outputs:", output_layer.detach())
print("Target outputs:", ys)

plt.plot(loss_arr)
plt.xlabel('Iterations')
plt.ylabel('Loss')
plt.grid(True)
plt.show()