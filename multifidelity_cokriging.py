import math
import torch
import gpytorch
import matplotlib.pyplot as plt

torch.manual_seed(0)

# ----- 1. Definizione funzioni low/high fidelity ----- #
def f_low(x):
    return torch.sin(2 * math.pi * x)

def f_high(x):
    # High fidelity "vera"
    return f_low(x) + 0.5 * x


# ----- 2. Training data con x diversi per low e high ----- #
# Puoi cambiare questi come vuoi
N_low = 25
N_high = 5

x_train_low = torch.linspace(0.0, 1.0, N_low)                # punti low
x_train_high = torch.linspace(0.1, 0.9, N_high)              # punti high

y_train_low = f_low(x_train_low) + 0.05 * torch.randn_like(x_train_low)
y_train_high = f_high(x_train_high) + 0.05 * torch.randn_like(x_train_high)

# Costruisco input 2D: [x, task]
# task=0 -> low fidelity, task=1 -> high fidelity
x_low  = torch.stack([x_train_low,  torch.zeros_like(x_train_low)],  dim=-1)
x_high = torch.stack([x_train_high, torch.ones_like(x_train_high)], dim=-1)

train_x = torch.cat([x_low, x_high], dim=0)   # [N_low+N_high, 2]
train_y = torch.cat([y_train_low, y_train_high], dim=0)   # [N_low+N_high]


# ----- 3. GP model (single output, task come feature) ----- #
class MFSingleOutputGP(gpytorch.models.ExactGP):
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

    
likelihood = gpytorch.likelihoods.GaussianLikelihood()
model = MFSingleOutputGP(train_x, train_y, likelihood)

# ----- 4. Training ----- #
model.train()
likelihood.train()

optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

training_iter = 100
for i in range(training_iter):
    optimizer.zero_grad()
    output = model(train_x)
    loss = -mll(output, train_y)
    loss.backward()
    if (i + 1) % 10 == 0:
        print(f"Iter {i+1}/{training_iter} - Loss: {loss.item():.4f}")
    optimizer.step()

# ----- 5. Predizione su griglia per high fidelity ----- #
model.eval()
likelihood.eval()

test_x = torch.linspace(0.0, 1.0, 200)

# Task = 1 per high-fidelity
test_x_high = torch.stack([test_x, torch.ones_like(test_x)], dim=-1)

with torch.no_grad(), gpytorch.settings.fast_pred_var():
    pred_high = likelihood(model(test_x_high))

mean_high = pred_high.mean           # [200]
lower_high, upper_high = pred_high.confidence_region()

# Funzione reale high-fidelity
true_high = f_high(test_x)

# Errore (predizione - vero)
error_high = mean_high - true_high


# ----- 6. Un solo plot con tutto ----- #
plt.figure(figsize=(10, 6))
ax1 = plt.gca()

# Funzione reale high-fidelity
ax1.plot(test_x.numpy(), true_high.numpy(), label="High fidelity (vera)", linewidth=2)

# GP mean
ax1.plot(test_x.numpy(), mean_high.numpy(), linestyle="--", label="GP mean (high)")

# Banda di confidenza 95%
ax1.fill_between(
    test_x.numpy(),
    lower_high.numpy(),
    upper_high.numpy(),
    alpha=0.3,
    label="95% conf."
)

# Punti di training low
ax1.scatter(
    x_train_low.numpy(),
    y_train_low.numpy(),
    marker="o",
    label="Training low-fid",
    alpha=0.8
)

# Punti di training high
ax1.scatter(
    x_train_high.numpy(),
    y_train_high.numpy(),
    marker="x",
    label="Training high-fid",
    alpha=0.8
)

# Curva dell'errore (mean_high - true_high)
ax1.fill_between(
    test_x.numpy(),
    (error_high+mean_high).numpy(),
    (mean_high-error_high).numpy(),
    alpha=0.3,
    label="Errors"
)

ax1.set_title("Multi-fidelity GP: funzione, confidenza, punti training e errore")
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.grid(True)
ax1.legend()

plt.tight_layout()


plt.savefig("gp_Cokriging_plot.png", dpi=300)
print("Figura salvata come gp_Cokriging_plot.png")