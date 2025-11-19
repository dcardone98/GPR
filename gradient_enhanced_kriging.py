# gradient_enhanced_kriging.py
#
# Gradient-Enhanced Kriging (GEK) in 1D.
# We observe both y(x) and dy/dx at the same inputs.
#
# Note: this uses GPyTorch's RBFKernelGrad and ConstantMeanGrad.

import math
import torch
import gpytorch

# ----- 1. Training data: y(x) and y'(x) -----
# True function:
#   y(x) = sin(2x) + cos(x)
#   y'(x) = 2 cos(2x) - sin(x)

lb, ub = 0.0, 3 * math.pi
n = 7

train_x = torch.linspace(lb, ub, n).unsqueeze(-1)  # [N, 1]

y_val = torch.sin(2 * train_x) + torch.cos(train_x)
y_der = 2 * torch.cos(2 * train_x) - torch.sin(train_x)

# Stack as [N, 2]: column 0 = value, column 1 = derivative
train_y = torch.cat([y_val, y_der], dim=1)

# Add small noise
train_y = train_y + 0.05 * torch.randn_like(train_y)

# ----- 2. GEK model using RBFKernelGrad -----
class GEKModel(gpytorch.models.ExactGP):
    """
    Multitask GP where task 0 = function value, task 1 = derivative.
    """
    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        # Mean and covariance that handle values + derivatives
        self.mean_module = gpytorch.means.ConstantMeanGrad()
        self.base_kernel = gpytorch.kernels.RBFKernelGrad()
        self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)

    def forward(self, x):
        mean_x = self.mean_module(x)   # [N, 2]
        covar_x = self.covar_module(x) # multitask covariance for value+grad
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)

likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=2)
model = GEKModel(train_x, train_y, likelihood)

# ----- 3. Train -----
model.train()
likelihood.train()

optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

training_iter = 80
for i in range(training_iter):
    optimizer.zero_grad()
    output = model(train_x)
    loss = -mll(output, train_y)
    loss.backward()
    if (i + 1) % 10 == 0:
        print(
            f"Iter {i+1}/{training_iter} - Loss: {loss.item():.3f} "
            f"lengthscale: {model.base_kernel.lengthscale.item():.3f} "
            f"noise: {model.likelihood.noise.item():.3f}"
        )
    optimizer.step()

# ----- 4. Predict y and y' on a fine grid -----
model.eval()
likelihood.eval()

test_x = torch.linspace(lb, ub, 200).unsqueeze(-1)

with torch.no_grad():
    preds = likelihood(model(test_x))       # MultitaskMultivariateNormal
    mean = preds.mean                       # [200, 2]
    lower, upper = preds.confidence_region()

print("\nExample predictions (value and derivative) at one test point:")
idx = 50
print(f"x = {test_x[idx].item():.3f}")
print(f"  mean y     = {mean[idx,0].item():.3f}")
print(f"  mean dy/dx = {mean[idx,1].item():.3f}")

import matplotlib.pyplot as plt

# ----- 5. Plot: funzione vera, mean GP, banda 95% e errore -----

# True function on test grid
with torch.no_grad():
    true_y = torch.sin(2 * test_x) + torch.cos(test_x)  # [200, 1]

# Convert to numpy for plotting
test_x_np   = test_x.squeeze(-1).numpy()
true_y_np   = true_y.squeeze(-1).numpy()
mean_y_np   = mean[:, 0].numpy()      # task 0 = valore
lower_y_np  = lower[:, 0].numpy()
upper_y_np  = upper[:, 0].numpy()

# Training points (solo i valori di funzione, task 0)
train_x_np  = train_x.squeeze(-1).numpy()
train_y_np  = train_y[:, 0].numpy()

# Errore: mean GP - funzione vera
error_np    = mean_y_np - true_y_np

# Varianza / std approssimata dalla banda di confidenza (mean ± 2*std)
# Qui assumiamo che 'upper' e 'lower' siano ~ mean ± 2*std
std_np      = (upper_y_np - lower_y_np) / 4.0

# fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# ----- Ax1: funzione + banda di confidenza -----
plt.title("Gradient-Enhanced Kriging in 1D (valore della funzione)")
plt.figure(figsize=(16, 9))

# Banda di confidenza 95% (mean ± 2 std)
plt.fill_between(
    test_x_np,
    lower_y_np,
    upper_y_np,
    alpha=0.3,
    label="95% confidence band"
)

# Banda di "errore ± std"
plt.fill_between(
    test_x_np,
    error_np + mean_y_np,
    mean_y_np - error_np,
    alpha=0.3,
    label="Error"
)

# Funzione vera
plt.plot(test_x_np, true_y_np, linestyle="--", label="True function")

# Mean GP
plt.plot(test_x_np, mean_y_np, label="GP mean")

# Punti di training (solo y, task 0)
plt.scatter(train_x_np, train_y_np, s=25, marker="x", label="Training points (y)")

plt.legend()
plt.ylabel("y")
plt.xlabel("x")

plt.tight_layout()


plt.savefig("gp_gradient_enhanced_kriging_plot.png", dpi=300)
print("Figura salvata come gp_gradient_enhanced_kriging_plot.png")