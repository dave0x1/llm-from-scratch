import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(42)

class SimpleMLP(nn.Module):
    def __init__(self, input_dim, l1_dim, l2_dim, out_dim):
        super(SimpleMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, l1_dim),
            nn.Tanh(),
            nn.Linear(l1_dim, l2_dim),
            nn.Tanh(),
            nn.Linear(l2_dim, out_dim)
        )
    def forward(self, x):
        return self.network(x).squeeze(-1)



model = SimpleMLP(input_dim=3, l1_dim=4, l2_dim=4, out_dim=1)
criterion = nn.MSELoss(reduction='sum')
optimizer = optim.SGD(model.parameters(), lr=0.01)

xs = torch.tensor([
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
])
ys = torch.tensor([1.0, -1.0, -1.0, 1.0])

epochs = 100
print("Starting training with torch.nn...")
for epoch in range(epochs):
    # Forward pass
    outputs = model(xs)
    loss = criterion(outputs, ys)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

print("\nFinal Predicted outputs:", outputs.detach())
print("Target outputs:", ys)


print(sum(p.numel() for p in model.parameters()))
    