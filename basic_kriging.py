# basic_kriging.py
#
# Simple 1D Gaussian Process Regression (Kriging) with GPyTorch.
# f(x) = sin(2πx) + noise

import math
import torch
import gpytorch

# ----- 1. Training data: 1D function -----
train_x = torch.linspace(0, 1, 7)          # shape [N]
true_f = torch.sin(2 * math.pi * train_x)   # noiseless
train_y = true_f + 0.1 * torch.randn_like(true_f)  # add Gaussian noise

# ----- 2. Define GP model (ExactGP) -----
class BasicGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        # Constant prior mean m(x)
        self.mean_module = gpytorch.means.ConstantMean()
        # Covariance: σ^2 * k(x, x') with RBF kernel
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel()
        )

        # self.covar_module = gpytorch.kernels.RBFKernel()
        
        # self.covar_module = gpytorch.kernels.MaternKernel(nu=2.5)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

# Likelihood p(y|f) = N(f, σ_n^2)
likelihood = gpytorch.likelihoods.GaussianLikelihood()
model = BasicGPModel(train_x, train_y, likelihood)

# ----- 3. Train the model -----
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
        print(f"Iter {i+1}/{training_iter} - Loss: {loss.item():.3f}")
    optimizer.step()

# ----- 4. Prediction on test points -----
model.eval()
likelihood.eval()

test_x = torch.linspace(0, 1, 200)
with torch.no_grad():
    pred = likelihood(model(test_x))
    mean = pred.mean          # shape [200]
    lower, upper = pred.confidence_region()

print("\nExample predictions:")
for i in range(0, 200, 50):
    print(f"x = {test_x[i].item():.2f}, mean = {mean[i].item():.3f}")


import matplotlib.pyplot as plt

# ----- 4bis. True function on test points (per confronto) -----
true_f_test = torch.sin(2 * math.pi * test_x)  # stessa funzione usata per generare i dati

# Errore "signed": GP_mean - true_function
error = mean - true_f_test     # può essere positivo o negativo

# Errore assoluto
abs_error = torch.abs(error)

# Dalla predizione abbiamo già:
# pred = likelihood(model(test_x))
# mean = pred.mean
# lower, upper = pred.confidence_region()

# Possiamo anche estrarre l'incertezza (deviazione standard)
std = pred.stddev  # shape [200]

print("\nEsempi di incertezza (std) sui primi punti di test:")
for i in range(0, 200, 50):
    print(
        f"x = {test_x[i].item():.2f}, mean = {mean[i].item():.3f}, "
        f"std = {std[i].item():.3f}"
    )

# ----- 5. Plot completo: dati, mean GP, incertezza -----
plt.figure(figsize=(8, 5))

# 1) Funzione vera (sinusoide liscia)
plt.plot(test_x.numpy(), true_f_test.numpy(), label="True function f(x)", linewidth=2)

# 2) Dati di training rumorosi
plt.scatter(train_x.numpy(), train_y.numpy(), label="Training data (noisy)", marker="x")

# 3) Mean del GP
plt.plot(test_x.numpy(), mean.numpy(), label="GP mean", linewidth=2)

# 4) Banda di confidenza (circa 95%): mean ± 2*std
plt.fill_between(
    test_x.numpy(),
    lower.numpy(),
    upper.numpy(),
    alpha=0.3,
    label="95% confidence region",
)

# Curva dell'errore (mean_high - true_high)
plt.fill_between(
    test_x.numpy(),
    (error+mean).numpy(),
    (mean-error).numpy(),
    alpha=0.3,
    label="Errors"
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Gaussian Process Regression on sin(2πx)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("gp_kriging_plot.png", dpi=300)
print("Figura salvata come gp_kriging_plot.png")

