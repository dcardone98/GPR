# =============================================================================
# Caso: fit di un modello surrogato (Ordinary Kriging) per dati FEM semplificati
# -----------------------------------------------------------------------------
# Contesto
# - Vogliamo sostituire un modello FEM costoso con un surrogato (kriging) che
#   approssima la risposta strutturale in funzione di due variabili di progetto:
#   1) n_ribs       → numero di nervature del cassone (x1)
#   2) t_shell [mm] → spessore del guscio (x2)
#
# Dati
# - Usiamo un piccolo DoE (qui 14 punti) su (n_ribs, t_shell).
# - Per ogni punto, immaginiamo di avere l’output FEM (es. σ_max o W_struct).
#   In questo esempio, per comodità, generiamo una risposta “sintetica” liscia.
#
# Modello (Ordinary Kriging)
# - Assume che punti vicini nel design space abbiano risposte simili.
# - Correlazione tra due punti Xi, Xj:
#     R_ij = exp( - Σ_k θ_k * |Xi_k - Xj_k|^p_k )
#   dove k scorre sulle 2 variabili (k=1: n_ribs, k=2: t_shell).
# - Iperparametri da stimare: θ = [θ1, θ2] (scale), p = [p1, p2] (smoothness).
#   → θ grande: variazione rapida lungo quella direzione (funzione più “rugosa”)
#   → p in [1,2]: 1 ~ esponenziale (meno liscio), 2 ~ gaussiano (molto liscio)
#
# Funzione obiettivo (NLL = Negative Log-Likelihood)
# - Stimiamo (θ, p) massimizzando la verosimiglianza dei dati (equivalente a
#   minimizzare la NLL). Usiamo la forma “concentrata” tipica dell’OK:
#     NLL(θ,p) = log|R(θ,p)| + n * log( (y - μ1)^T R(θ,p)^{-1} (y - μ1) / n )
#   con μ stimata secondo i classici passi dell’Ordinary Kriging.
#
# Ottimizzazione
# - Usiamo scipy.minimize (metodo L-BFGS-B) con bounds:
#     logθ liberi (ottimizziamo in log-spazio per stabilità numerica),
#     p ∈ [1, 2].
# - Nel paper originale: p è “facile” per un locale; θ può richiedere globali
#   (es. basin-hopping) perché la NLL può avere minimi locali.
#
# Predizione
# - Una volta stimati (θ*, p*), il kriging:
#   1) interpola i punti di training,
#   2) predice su nuovi (n_ribs, t_shell) → utile per esplorare/ottimizzare.
# - Nel “Prediction demo” stampiamo:
#     x_test        → input (12 ribs, 2.8 mm)
#     true_response → “valore vero” (qui dalla funzione sintetica)
#     kriging_pred  → valore previsto dal surrogato
#
# Come adattarlo al tuo caso FEM reale
# - Sostituisci la funzione sintetica con i tuoi output FEM (σ_max o W_struct).
# - Mantieni la parte di NLL/fit invariata: stima (θ, p) dai tuoi 14+ campioni.
# - Usa il surrogato per:
#     * vincolo: σ̂_max(n_ribs, t_shell) ≤ σ_allow,
#     * obiettivo: minimizzare Ŵ_struct(n_ribs, t_shell) sotto il vincolo.
# - Se la NLL è “difficile”, valuta basin-hopping (random restarts + minimize).
# =============================================================================

# Demo: fitting kriging hyperparameters (θ1, θ2, p1, p2) with scipy.minimize
# on a tiny synthetic dataset that mimics (n_ribs, t_shell) → response (e.g., σ_max or W_struct).
#
# Notes:
# - Ordinary kriging with exponential-power correlation:
#     R_ij = exp( - sum_k θ_k * |x_i,k - x_j,k| ** p_k )
# - We optimize the concentrated (profile) negative log-likelihood:
#     NLL(θ,p) = log|R| + n * log( (y - 1*β)^T R^{-1} (y - 1*β) / n ),
#   where β = (1^T R^{-1} 1)^{-1} 1^T R^{-1} y   (ordinary kriging mean)
# - Bounds: p_k ∈ [1, 2], θ_k ∈ [1e-5, 1e2] (kept modest for the demo)
#
# This mirrors what the paper describes: use scipy.minimize to fit θ,p from the 14 FEM samples.

import numpy as np
from numpy.linalg import slogdet, solve
from scipy.optimize import minimize

rng = np.random.default_rng(42)

# ---- 1) Build a small "DoE" over (n_ribs, t_shell) with 14 points ----
n_pts = 14
# n_ribs ∈ [5, 19] (integers), t_shell ∈ [2.0, 3.4]
n_ribs = rng.integers(5, 20, size=n_pts)
t_shell = rng.uniform(2.0, 3.4, size=n_pts)
X = np.column_stack([n_ribs, t_shell]).astype(float)

# ---- 2) Synthetic "true" response to mimic FEM output (e.g., σ_max) ----
# A smooth function with interaction + slight nonlinearity
def true_response(x):
    ribs, t = x[..., 0], x[..., 1]
    # example: higher ribs lowers stress, higher thickness lowers stress
    # include a mild interaction and curvature
    return (
        300
        - 6.0 * (ribs - 5)
        - 25.0 * (t - 2.0)
        + 3.0 * np.sin(0.6 * ribs) * np.cos(1.5 * (t - 2.0))
        + 0.9 * (t - 2.7) ** 2
    )

y = true_response(X)

# ---- 3) Ordinary kriging pieces: correlation matrix and NLL ----
def corr_matrix(X, theta, p):
    # X: (n, d), theta: (d,), p: (d,)
    # R_ij = exp( - sum_k θ_k * |Δx_k|^p_k )
    n, d = X.shape
    R = np.ones((n, n))
    # compute pairwise
    for i in range(n):
        for j in range(i + 1, n):
            diff = np.abs(X[i] - X[j])
            val = np.exp(-np.sum(theta * (diff ** p)))
            R[i, j] = val
            R[j, i] = val
    # add tiny nugget for numerical stability
    R += 1e-10 * np.eye(n)
    return R

def ordinary_kriging_nll(params, X, y):
    # params = [log_theta1, log_theta2, p1, p2] (we optimize log theta for stability)
    log_theta = np.array(params[:2])
    p = np.array(params[2:])
    theta = np.exp(log_theta)  # ensure positivity
    
    # bounds for p in [1,2] are handled by optimizer; here just clip for safety
    p = np.clip(p, 1.0, 2.0)
    
    R = corr_matrix(X, theta, p)
    n = len(y)
    one = np.ones(n)
    
    # Solve systems with R
    try:
        R_inv_one = solve(R, one)
        R_inv_y = solve(R, y)
    except np.linalg.LinAlgError:
        return np.inf
    
    one_Rinv_one = one @ R_inv_one
    if one_Rinv_one <= 0:
        return np.inf
    
    beta = (one @ R_inv_y) / one_Rinv_one  # GLS estimate of mean
    resid = y - beta * one
    R_inv_resid = solve(R, resid)
    
    # profile sigma^2
    sigma2 = (resid @ R_inv_resid) / n
    if sigma2 <= 0:
        return np.inf
    
    sign, logdetR = slogdet(R)
    if sign <= 0:
        return np.inf
    
    # Concentrated NLL: log|R| + n * log(sigma^2)
    nll = logdetR + n * np.log(sigma2)
    return nll

# ---- 4) Optimize with scipy.minimize ----
# Initialize params: log_theta in [-2, 2] → theta ~ [0.14, 7.4]; p in [1,2]
x0 = np.array([0.0, 0.0, 1.5, 1.5])  # [logθ1, logθ2, p1, p2]
bounds = [(-5, 5), (-5, 5), (1.0, 2.0), (1.0, 2.0)]

res = minimize(
    fun=ordinary_kriging_nll,
    x0=x0,
    args=(X, y),
    method="L-BFGS-B",
    bounds=bounds,
    options=dict(maxiter=500, ftol=1e-9)
)

opt_log_theta = res.x[:2]
opt_theta = np.exp(opt_log_theta)
opt_p = res.x[2:]

print("Optimization success:", res.success)
print("Message:", res.message)
print("Function evaluations:", res.nfev)
print("\n--- Estimated hyperparameters (kriging) ---")
print("theta*: ", opt_theta)
print("p*     :", opt_p)
print("NLL*   :", res.fun)

# ---- 5) (Optional) Show how you'd use the fitted model to predict a new point ----
# Simple OK predictor (without variance here) for illustration
def ordinary_kriging_predict(X_train, y_train, x_new, theta, p):
    R = corr_matrix(X_train, theta, p)
    n = len(y_train)
    one = np.ones(n)
    R_inv = np.linalg.inv(R)
    beta = (one @ (R_inv @ y_train)) / (one @ (R_inv @ one))
    
    # correlation vector between x_new and training points
    diffs = np.abs(X_train - x_new)
    r = np.exp(-np.sum(theta * (diffs ** p), axis=1))
    
    y_hat = beta + r @ (R_inv @ (y_train - beta * one))
    return y_hat

x_test = np.array([12.0, 2.8])  # (n_ribs, t_shell)
y_true = true_response(x_test)
y_pred = ordinary_kriging_predict(X, y, x_test, opt_theta, opt_p)

print("\n--- Prediction demo ---")
print("x_test       :", x_test)
print("true_response:", float(y_true))
print("kriging_pred :", float(y_pred))
