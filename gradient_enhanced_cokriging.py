# gradient_enhanced_cokriging.py
#
# Gradient-Enhanced CoKriging / multi-fidelity.
#
# Low-fidelity GP:    GEK on Y_L(x) and dY_L/dx
# Discrepancy GP:     GEK on d(x) = Y_H(x) - rho Y_L(x) and dd/dx
# High-fidelity pred: Y_H(x) ≈ rho * E[Y_L(x)] + E[d(x)]

import math
import torch
import gpytorch

# Reuse the GEK model class from the previous script
class GEKModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMeanGrad()
        self.base_kernel = gpytorch.kernels.RBFKernelGrad()
        self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)
    
# ----- 1. Define low-fidelity, discrepancy and high-fidelity functions -----
rho = 1.5

def f_L(x):
    return torch.sin(2 * math.pi * x)

def df_L(x):
    return 2 * math.pi * torch.cos(2 * math.pi * x)

def d_fun(x):
    return x ** 2

def dd_fun(x):
    return 2 * x

def f_H(x):
    return rho * f_L(x) + d_fun(x)

# ----- 2. Training data (low- and high-fidelity points) -----
# For simplicity: same points for L and H (puoi cambiare se vuoi)
train_x_L = torch.linspace(0, 1, 5).unsqueeze(-1)
train_x_H = torch.linspace(0, 1, 2).unsqueeze(-1)  # fewer expensive points

# Low-fidelity values + derivatives
yL_val = f_L(train_x_L)
yL_der = df_L(train_x_L)
train_y_L = torch.cat([yL_val, yL_der], dim=1) + 0.02 * torch.randn_like(yL_val).repeat(1,2)

# Discrepancy values + derivatives at high-fidelity points
yH_val = f_H(train_x_H)
yL_val_on_H = f_L(train_x_H)
disc_val = yH_val - rho * yL_val_on_H

disc_der = dd_fun(train_x_H)  # derivative of d(x)
train_y_disc = torch.cat([disc_val, disc_der], dim=1) + 0.02 * torch.randn_like(disc_val).repeat(1,2)

# ----- 3. Build and train GEK for low-fidelity -----
likelihood_L = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=2)
model_L = GEKModel(train_x_L, train_y_L, likelihood_L)

model_L.train()
likelihood_L.train()

opt_L = torch.optim.Adam(model_L.parameters(), lr=0.1)
mll_L = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood_L, model_L)

for i in range(60):
    opt_L.zero_grad()
    out = model_L(train_x_L)
    loss = -mll_L(out, train_y_L)
    loss.backward()
    if (i + 1) % 15 == 0:
        print(f"[Low-fidelity] Iter {i+1}/60 - Loss: {loss.item():.3f}")
    opt_L.step()

# ----- 4. Build and train GEK for discrepancy -----
likelihood_d = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=2)
model_d = GEKModel(train_x_H, train_y_disc, likelihood_d)

model_d.train()
likelihood_d.train()

opt_d = torch.optim.Adam(model_d.parameters(), lr=0.1)
mll_d = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood_d, model_d)

for i in range(60):
    opt_d.zero_grad()
    out = model_d(train_x_H)
    loss = -mll_d(out, train_y_disc)
    loss.backward()
    if (i + 1) % 15 == 0:
        print(f"[Discrepancy] Iter {i+1}/60 - Loss: {loss.item():.3f}")
    opt_d.step()

# ----- 5. High-fidelity prediction combining the two models -----
model_L.eval()
likelihood_L.eval()
model_d.eval()
likelihood_d.eval()

test_x = torch.linspace(0, 1, 200).unsqueeze(-1)

with torch.no_grad():
    # Predict low-fidelity values (task 0 of GEK = function value)
    pred_L = likelihood_L(model_L(test_x))
    mean_L = pred_L.mean[:, 0]  # [200]

    # Predict discrepancy values
    pred_d = likelihood_d(model_d(test_x))
    mean_d = pred_d.mean[:, 0]  # [200]

    # Combine: high-fidelity mean
    mean_H = rho * mean_L + mean_d

print("\nExample high-fidelity predictions from GE-CoKriging:")
for i in range(0, 200, 50):
    x_i = test_x[i].item()
    print(
        f"x = {x_i:.2f}, mean_H = {mean_H[i].item():.3f}, "
        f"true_H = {f_H(torch.tensor([x_i])).item():.3f}"
    )

import matplotlib.pyplot as plt
# ----- Prediction -----

test_x = torch.linspace(0, 1, 200).unsqueeze(-1)

with torch.no_grad():
    # Low-fidelity GP (task 0 = valore della funzione)
    pred_L = likelihood_L(model_L(test_x))
    mean_L = pred_L.mean[:, 0]          # [200]
    var_L  = pred_L.variance[:, 0]      # [200]

    # Discrepancy GP
    pred_d = likelihood_d(model_d(test_x))
    mean_d = pred_d.mean[:, 0]
    var_d  = pred_d.variance[:, 0]

    # High-fidelity: mean e var (assumendo indipendenza tra L e d)
    mean_H = rho * mean_L + mean_d
    var_H  = rho**2 * var_L + var_d
    std_H  = torch.sqrt(var_H)

    true_H = f_H(test_x).squeeze(-1)

# ---- Passaggio a numpy ----
test_x_np   = test_x.squeeze(-1).numpy()
mean_H_np   = mean_H.numpy()
true_H_np   = true_H.numpy()
std_H_np    = std_H.numpy()
lower_y_np  = mean_H_np - 2.0 * std_H_np
upper_y_np  = mean_H_np + 2.0 * std_H_np

train_x_L_np = train_x_L.squeeze(-1).numpy()
train_x_H_np = train_x_H.squeeze(-1).numpy()
train_y_L_on_Hf_np = f_H(train_x_L).squeeze(-1).numpy()
train_y_H_np       = f_H(train_x_H).squeeze(-1).numpy()


# Errore: mean GP - funzione vera
error_np    = mean_H_np - true_H_np

plt.figure()


plt.plot(test_x_np, true_H_np, label="True high-fidelity f_H(x)")
plt.plot(test_x_np, mean_H_np, linestyle='--', label="GE-CoKriging mean")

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
    error_np + mean_H_np,
    mean_H_np - error_np,
    alpha=0.3,
    label="Error"
)

plt.scatter(train_x_L_np, train_y_L_on_Hf_np, marker='o', label="Low-fidelity x locations")
plt.scatter(train_x_H_np, train_y_H_np, marker='x', label="High-fidelity points")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.title("Gradient-Enhanced CoKriging: mean vs true f_H, with low/high-fidelity points")
plt.grid(True)
    
    
    
plt.savefig("gp_gradient_enhanced_Cokriging_plot.png", dpi=300)
print("Figura salvata come gp_gradient_enhanced_Cokriging_plot.png")


