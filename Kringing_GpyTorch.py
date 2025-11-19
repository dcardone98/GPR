# =============================================================================
# Caso: fit di un modello surrogato (GP esatto con GPyTorch) per dati FEM semplificati
# -----------------------------------------------------------------------------
# Contesto
# - Sostituiamo un FEM costoso con un Gaussian Process (GP) che approssima
#   la risposta strutturale in funzione di due variabili di progetto:
#   1) n_ribs       → numero di nervature del cassone (x1)
#   2) t_shell [mm] → spessore del guscio (x2)
#
# Dati
# - DoE di 14 punti su (n_ribs, t_shell). In un caso reale caricheresti qui i
#   tuoi output FEM (es. σ_max o W_struct). Qui usiamo una funzione sintetica.
#
# Modello (GPyTorch)
# - Usiamo un Exact GP con:
#     mean      = ConstantMean
#     kernel    = ScaleKernel( MaternKernel(ard_num_dims=2, nu=2.5) )
#     noise     = Gaussian likelihood
#   ARD abilita una lunghezza di scala diversa per ciascuna variabile (x1, x2),
#   analogo concettuale a θ per direzione. Il parametro di "liscezza" p del kriging
#   qui è rappresentato dalla scelta di ν del Matérn (nu=0.5,1.5,2.5 ⇒ meno/più liscio).
#
# Training
# - Ottimizziamo gli iperparametri massimizzando la log-likelihood marginale
#   (equivalente a minimizzare la NLL) con Adam. Stampiamo lunghezze di scala
#   per dimensione, outputscale e noise.
#
# Predizione
# - Prediciamo su x_test = [12, 2.8] e mostriamo media e deviazione standard.
#
# Come adattarlo al tuo FEM
# - Sostituisci `true_response(X)` con i tuoi output FEM per i 14 punti.
# - Il resto (fit e predizione) resta invariato.
# =============================================================================
# =============================================================================
# GPyTorch: Surrogato GP (Matern ARD) + Grafico 3D (superficie GP + punti DoE)
# -----------------------------------------------------------------------------
# Cosa fa:
# - Genera 14 punti DoE su (n_ribs, t_shell)
# - Costruisce un GP esatto con kernel Matérn (ARD) e stima iperparametri
#   massimizzando la log-likelihood marginale
# - Disegna un unico grafico 3D con:
#     * Superficie: media predetta del GP su una griglia nel design space
#     * Punti: i 14 campioni (DoE)
#
# Note:
# - ARD: una lunghezza di scala per ogni variabile (n_ribs, t_shell)
# - ν del Matérn controlla “liscezza”: 0.5 (~ rough), 1.5 (media), 2.5 (liscia)
# - Per robustezza si può fare multi-start sugli iperparametri: vedi sezione opzionale
# =============================================================================

import math
import torch
import gpytorch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ---------- Config ----------
torch.manual_seed(42)
NU = 2.5            # cambia in 1.5 per funzione più “ruvida”
N_EPOCHS = 400
LR = 0.1
N_GRID = 50         # risoluzione griglia per superficie
# ---------------------------

# ---------- DoE (14 punti) ----------
n_pts = 14
n_ribs = torch.randint(low=5, high=20, size=(n_pts,), dtype=torch.float32)      # [5,19]
t_shell = 2.0 + (3.4 - 2.0) * torch.rand(n_pts)                                 # [2.0,3.4]
X = torch.stack([n_ribs, t_shell], dim=1)                                       # (14,2)

# ---------- Risposta sintetica (mima σ_max o W_struct) ----------
def true_response(X):
    ribs = X[..., 0]
    t    = X[..., 1]
    return (
        300.0
        - 6.0 * (ribs - 5.0)
        - 25.0 * (t - 2.0)
        + 3.0 * torch.sin(0.6 * ribs) * torch.cos(1.5 * (t - 2.0))
        + 0.9 * (t - 2.7) ** 2
    )

y = true_response(X)

# ---------- Normalizzazione input (consigliata) ----------
X_mean, X_std = X.mean(0), X.std(0)
Xn = (X - X_mean) / X_std

# ---------- Modello GP esatto con Matérn(ν, ARD) ----------
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, nu=2.5):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        base = gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=train_x.shape[-1])
        self.covar_module = gpytorch.kernels.ScaleKernel(base)

    def forward(self, x):
        mean = self.mean_module(x)
        cov  = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, cov)

likelihood = gpytorch.likelihoods.GaussianLikelihood()
model = ExactGPModel(Xn, y, likelihood, nu=NU)

# ---------- Training (massimizzazione MLL ≡ minimizzazione NLL) ----------
model.train(); likelihood.train()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

for _ in range(N_EPOCHS):
    optimizer.zero_grad()
    output = model(Xn)
    loss = -mll(output, y)  # NLL
    loss.backward()
    optimizer.step()

# (Opzionale) Stampa iperparametri
ls = model.covar_module.base_kernel.lengthscale.detach().view(-1)  # lengthscales per dimensione (su input normalizzati)
print("Lengthscales (ARD):", ls.tolist())
print("Outputscale:", float(model.covar_module.outputscale.detach()))
print("Noise:", float(model.likelihood.noise.detach()))

# ---------- Griglia per superficie 3D ----------
ribs_grid = np.linspace(5.0, 19.0, N_GRID)
ts_grid   = np.linspace(2.0, 3.4, N_GRID)
RR, TT = np.meshgrid(ribs_grid, ts_grid)                       # (N_GRID, N_GRID)
grid = np.stack([RR.ravel(), TT.ravel()], axis=1)
grid_t = torch.tensor(grid, dtype=torch.float32)
grid_tn = (grid_t - X_mean) / X_std

# ---------- Predizione GP sulla griglia ----------
model.eval(); likelihood.eval()
with torch.no_grad(), gpytorch.settings.fast_pred_var():
    pred = likelihood(model(grid_tn))
    mean = pred.mean.cpu().numpy().reshape(RR.shape)

# ---------- Grafico 3D (unico plot) ----------
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')

# Superficie della media predetta
ax.plot_surface(RR, TT, mean, linewidth=0, antialiased=True)

# Punti DoE sopra la superficie
ax.scatter(X[:, 0].numpy(), X[:, 1].numpy(), y.numpy(), s=40)

ax.set_xlabel('n_ribs')
ax.set_ylabel('t_shell [mm]')
ax.set_zlabel('Response (e.g., σ_max or W_struct)')
ax.set_title(f'GPyTorch surrogate (Matern ν={NU}) — mean surface + DoE')

plt.tight_layout()
plt.show()

plt.savefig("gp_surface.png", dpi=200, bbox_inches="tight")
# opzionale: anche in PDF vettoriale
# plt.savefig("gp_surface.pdf", bbox_inches="tight")
plt.close()



# =============================================================================
# (OPZIONALE) MULTI-START SUGLI IPERPARAMETRI
# - Da usare quando l’ottimizzazione è instabile: proviamo diversi init casuali
# - Esempio rapido (commentato). Sostituisci il blocco training con questo:
#
# best_loss = float('inf'); best_state = None
# for seed in range(5):   # 5 tentativi
#     torch.manual_seed(100 + seed)
#     # reset parametri
#     model = ExactGPModel(Xn, y, likelihood.__class__(), nu=NU)
#     model.train(); model.likelihood.train()
#     # (ri)ottimizzatore
#     optimizer = torch.optim.Adam(model.parameters(), lr=LR)
#     mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
#     for _ in range(N_EPOCHS):
#         optimizer.zero_grad()
#         output = model(Xn)
#         loss = -mll(output, y)
#         loss.backward()
#         optimizer.step()
#     if loss.item() < best_loss:
#         best_loss = loss.item()
#         best_state = model.state_dict()
# # carica best_state e prosegui con predizione/plot
# =============================================================================
