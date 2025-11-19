"""
Single test function + 4 surrogate models:
- Kriging (GPR)
- CoKriging (multi-fidelity)
- Gradient-Enhanced Kriging (GEK)
- Gradient-Enhanced CoKriging (GE-CoKriging)

Requirements:
    pip install torch gpytorch matplotlib
"""

import math
import torch
import gpytorch
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(0)

# ============================================================
# 1. Single "true" function (high-fidelity) + derived versions
# ============================================================

def true_function(x):
    """
    High-fidelity scalar function f_H(x).
    x: tensor of shape [N, 1] (or [N]).
    """
    return torch.sin(2 * math.pi * x) + 0.3 * torch.cos(4 * math.pi * x)


def true_function_grad(x):
    """
    Gradient df_H/dx using autograd.
    """
    x_req = x.clone().detach().requires_grad_(True)
    y = true_function(x_req)
    (dy_dx,) = torch.autograd.grad(y.sum(), x_req)
    return dy_dx


def low_fidelity_function(x):
    """
    Low-fidelity function f_L(x) built from the same true_function
    with a simple bias + trend.
    """
    return true_function(x) - 0.5 * x + 0.2


def low_fidelity_grad(x):
    x_req = x.clone().detach().requires_grad_(True)
    y = low_fidelity_function(x_req)
    (dy_dx,) = torch.autograd.grad(y.sum(), x_req)
    return dy_dx


rho = 1.2  # scaling factor between low- and high-fidelity


def discrepancy_function(x):
    """
    Discrepancy d(x) = f_H(x) - rho * f_L(x).
    """
    return true_function(x) - rho * low_fidelity_function(x)


def discrepancy_grad(x):
    x_req = x.clone().detach().requires_grad_(True)
    y = discrepancy_function(x_req)
    (dy_dx,) = torch.autograd.grad(y.sum(), x_req)
    return dy_dx


# ============================================================
# 2. Kriging / GPR
# ============================================================

class _BasicGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel()
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class KrigingSurrogate:
    """
    Standard single-output Kriging / GPR.
    """

    def __init__(self, train_x, train_y):
        self.train_x = train_x
        self.train_y = train_y
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        self.model = _BasicGPModel(train_x, train_y, self.likelihood)

    def train(self, iters=100, lr=0.1):
        self.model.train()
        self.likelihood.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)

        for i in range(iters):
            optimizer.zero_grad()
            output = self.model(self.train_x)
            loss = -mll(output, self.train_y)
            loss.backward()
            optimizer.step()

    def predict(self, x_test):
        self.model.eval()
        self.likelihood.eval()
        with torch.no_grad():
            pred = self.likelihood(self.model(x_test))
        return pred.mean, pred.variance


# ============================================================
# 3. CoKriging (multi-fidelity, 2 outputs: low & high)
# ============================================================

class _MultiTaskGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, num_tasks=2):
        super().__init__(train_x, train_y, likelihood)
        # Mean: one constant mean per task
        base_mean = gpytorch.means.ConstantMean()
        self.mean_module = gpytorch.means.MultitaskMean(
            base_means=base_mean,    # <--- QUI il nome giusto
            num_tasks=num_tasks
        )
        # Kernel: input kernel (RBF) ⊗ task kernel (coregionalization)
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            gpytorch.kernels.RBFKernel(),
            num_tasks=num_tasks,
            rank=1
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)


class CoKrigingSurrogate:
    """
    Simple 2-task CoKriging: task 0 = low-fidelity, task 1 = high-fidelity.
    Same x locations for both, for simplicity.
    """

    def __init__(self, train_x, y_low, y_high):
        self.train_x = train_x
        train_y = torch.stack([y_low, y_high], dim=-1)  # [N, 2]
        self.train_y = train_y
        self.likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=2)
        self.model = _MultiTaskGPModel(train_x, train_y, self.likelihood, num_tasks=2)

    def train(self, iters=100, lr=0.1):
        self.model.train()
        self.likelihood.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)

        for i in range(iters):
            optimizer.zero_grad()
            output = self.model(self.train_x)
            loss = -mll(output, self.train_y)
            loss.backward()
            optimizer.step()

    def predict(self, x_test):
        """
        Returns mean_low, mean_high.
        """
        self.model.eval()
        self.likelihood.eval()
        with torch.no_grad():
            preds = self.likelihood(self.model(x_test))
        mean = preds.mean  # [N_test, 2]
        return mean[:, 0], mean[:, 1]


# ============================================================
# 4. Gradient-Enhanced Kriging (value + derivative)
# ============================================================

class _GEKModel(gpytorch.models.ExactGP):
    """
    Single-input 1D GEK where task 0 = function value, task 1 = derivative.
    """

    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMeanGrad()
        self.base_kernel = gpytorch.kernels.RBFKernelGrad()
        self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)


class GradientEnhancedKrigingSurrogate:
    """
    GEK: one function, 2 tasks (value + derivative).
    """

    def __init__(self, train_x, y_val, y_grad):
        self.train_x = train_x
        train_y = torch.cat([y_val, y_grad], dim=1)  # [N, 2]
        self.train_y = train_y
        self.likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=2)
        self.model = _GEKModel(train_x, train_y, self.likelihood)

    def train(self, iters=100, lr=0.1):
        self.model.train()
        self.likelihood.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)

        for i in range(iters):
            optimizer.zero_grad()
            output = self.model(self.train_x)
            loss = -mll(output, self.train_y)
            loss.backward()
            optimizer.step()

    def predict(self, x_test):
        """
        Returns mean_value, mean_derivative on test points.
        """
        self.model.eval()
        self.likelihood.eval()
        with torch.no_grad():
            preds = self.likelihood(self.model(x_test))
        mean = preds.mean  # [N_test, 2]
        return mean[:, 0], mean[:, 1]


# ============================================================
# 5. Gradient-Enhanced CoKriging (multi-fidelity + gradients)
# ============================================================

class GradientEnhancedCoKrigingSurrogate:
    """
    Very simple GE multi-fidelity model:
    - GEK on low-fidelity f_L (value + derivative)
    - GEK on discrepancy d(x) = f_H(x) - rho f_L(x) (value + derivative)
    - High-fidelity prediction: E[f_H(x)] = rho * E[f_L(x)] + E[d(x)]
    """

    def __init__(self, train_x, rho):
        self.train_x = train_x
        self.rho = rho

        # Low-fidelity data
        yL_val = low_fidelity_function(train_x)
        yL_grad = low_fidelity_grad(train_x)
        train_y_L = torch.cat([yL_val, yL_grad], dim=1)

        # Discrepancy data (using full high-fidelity & low-fidelity at same x)
        disc_val = discrepancy_function(train_x)
        disc_grad = discrepancy_grad(train_x)
        train_y_disc = torch.cat([disc_val, disc_grad], dim=1)

        # Two GEK models
        self.lik_L = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=2)
        self.model_L = _GEKModel(train_x, train_y_L, self.lik_L)

        self.lik_d = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=2)
        self.model_d = _GEKModel(train_x, train_y_disc, self.lik_d)

        self.train_y_L = train_y_L
        self.train_y_disc = train_y_disc

    def train(self, iters=80, lr=0.1):
        # Train low-fidelity GEK
        self.model_L.train()
        self.lik_L.train()
        opt_L = torch.optim.Adam(self.model_L.parameters(), lr=lr)
        mll_L = gpytorch.mlls.ExactMarginalLogLikelihood(self.lik_L, self.model_L)

        for i in range(iters):
            opt_L.zero_grad()
            out = self.model_L(self.train_x)
            loss = -mll_L(out, self.train_y_L)
            loss.backward()
            opt_L.step()

        # Train discrepancy GEK
        self.model_d.train()
        self.lik_d.train()
        opt_d = torch.optim.Adam(self.model_d.parameters(), lr=lr)
        mll_d = gpytorch.mlls.ExactMarginalLogLikelihood(self.lik_d, self.model_d)

        for i in range(iters):
            opt_d.zero_grad()
            out = self.model_d(self.train_x)
            loss = -mll_d(out, self.train_y_disc)
            loss.backward()
            opt_d.step()

    def predict(self, x_test):
        """
        Returns mean high-fidelity prediction f_H(x) = rho*E[f_L] + E[d].
        """
        self.model_L.eval()
        self.lik_L.eval()
        self.model_d.eval()
        self.lik_d.eval()

        with torch.no_grad():
            pred_L = self.lik_L(self.model_L(x_test))
            mean_L = pred_L.mean[:, 0]  # take value task

            pred_d = self.lik_d(self.model_d(x_test))
            mean_d = pred_d.mean[:, 0]

        mean_H = self.rho * mean_L + mean_d
        return mean_H


# ============================================================
# 6. Example: train all models and plot in a single figure
# ============================================================

if __name__ == "__main__":
    # Common training points (same x for all models, for simplicity)
    train_x = torch.linspace(0, 1, 6).unsqueeze(-1)
    train_y = true_function(train_x).squeeze(-1)

    # --- Kriging: use high-fidelity values with noise ---
    y_train = true_function(train_x) + 0.05 * torch.randn_like(train_x)
    y_train = y_train.squeeze(-1)
    krig = KrigingSurrogate(train_x, y_train)
    krig.train(iters=150)

    # --- CoKriging: low + high at same x ---
    y_low = low_fidelity_function(train_x).squeeze(-1)
    y_high = true_function(train_x).squeeze(-1)
    cokrig = CoKrigingSurrogate(train_x, y_low, y_high)
    cokrig.train(iters=150)

    # --- GEK: value + gradient of high-fidelity ---
    y_val = true_function(train_x)
    y_grad = true_function_grad(train_x)
    gek = GradientEnhancedKrigingSurrogate(train_x, y_val, y_grad)
    gek.train(iters=150)

    # --- GE-CoKriging: low-fidelity + discrepancy (both GEK) ---
    ge_cokrig = GradientEnhancedCoKrigingSurrogate(train_x, rho=rho)
    ge_cokrig.train(iters=120)

    # --- Test grid & true function ---
    test_x = torch.linspace(0, 1, 400).unsqueeze(-1)
    true_y = true_function(test_x).squeeze(-1)

    # Predictions
    mean_krig, _ = krig.predict(test_x)
    error_krig = mean_krig - true_y
    _, mean_gek_grad = gek.predict(test_x)   # just to show derivative if you want
    mean_gek_val, _ = gek.predict(test_x)
    error_gek = mean_gek_val - true_y

    _, mean_cokrig_high = cokrig.predict(test_x)
    error_cokrig = mean_cokrig_high - true_y
    mean_ge_cokrig = ge_cokrig.predict(test_x)
    error_ge_cokrig = mean_ge_cokrig - true_y

    # --- Single plot ---
    plt.figure(figsize=(16, 9))
    tx = test_x.squeeze(-1).numpy()

    plt.plot(tx, true_y.numpy(), "k-", label="True function (high-fidelity)")
    plt.plot(tx, mean_krig.detach().numpy(), label="Kriging")
    # plt.fill_between(tx, error_krig + mean_krig, mean_krig - error_krig, alpha=0.3, label="Error Kriging")
    plt.plot(tx, mean_cokrig_high.detach().numpy(), label="CoKriging (high-fid)")
    # plt.fill_between(tx, error_gek + mean_cokrig_high, mean_cokrig_high - error_gek, alpha=0.3, label="Error CoKriging")
    plt.plot(tx, mean_gek_val.detach().numpy(), label="GE Kriging")
    # plt.fill_between(tx, error_cokrig + mean_gek_val, mean_gek_val - error_cokrig, alpha=0.3, label="Error GE Kriging")
    plt.plot(tx, mean_ge_cokrig.detach().numpy(), label="GE CoKriging")
    # plt.fill_between(tx, error_ge_cokrig + mean_ge_cokrig, mean_ge_cokrig - error_ge_cokrig, alpha=0.3, label="Error GE CoKriging")

    plt.scatter(train_x.squeeze(-1).numpy(),
                true_function(train_x).squeeze(-1).numpy(),
                s=20, c="k", marker="x", label="Training points")

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.tight_layout()

    plt.savefig("gp_ALL_together_plot.png", dpi=300)
    print("Figura salvata come gp_ALL_together_plot.png")

    
    plt.figure(figsize=(16, 9))
    plt.title("ERROR'S MODELS")

    plt.plot(tx, np.zeros_like(tx), "k-", label="True function")
    plt.plot(tx, error_krig, label="Kriging")
    plt.plot(tx, error_cokrig, label="CoKriging (high-fid)")
    plt.plot(tx, error_gek, label="GE Kriging")
    plt.plot(tx, error_ge_cokrig, label="GE CoKriging")
    
    plt.xlabel("x")
    plt.ylabel("Error of f(x)")
    plt.legend()
    plt.tight_layout()

    plt.savefig("gp_ALL_together_plot_errors.png", dpi=300)
    print("Figura salvata come gp_ALL_together_plot_errors.png")
    
