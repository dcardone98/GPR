"""
Rosenbrock function toolkit
---------------------------
Includes:
- nD Rosenbrock function, gradient, Hessian
- 2D plotting helpers (contour & surface)
- Simple Gradient Descent with backtracking line search
- BFGS via SciPy (if available) as a reference solver

Usage (quick start):
    python rosenbrock_toolkit.py --demo

Or from another script/notebook:
    from rosenbrock_toolkit import rosen, grad_rosen, hess_rosen, gd_solve, bfgs_solve
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Callable, Tuple, Iterable, Optional

import numpy as np

try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

try:
    from scipy import optimize
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


# ----------------------------
# Core: Rosenbrock in n-dim
# ----------------------------

def _as_1d(x: np.ndarray | Iterable[float]) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        x = x[None]
    if x.ndim != 1:
        raise ValueError("x must be a 1D array-like of shape (n,)")
    return x


def rosen(x: np.ndarray | Iterable[float], a: float = 1.0, b: float = 100.0) -> float:
    """nD Rosenbrock function.
    f(x) = sum_{i=1}^{n-1} [ b*(x[i+1]-x[i]^2)^2 + (a - x[i])^2 ]
    Minimum at x* = (a, a, ..., a), f(x*) = 0.
    """
    x = _as_1d(x)
    xi = x[:-1]
    xnext = x[1:]
    return np.sum(b * (xnext - xi**2) ** 2 + (a - xi) ** 2, dtype=float)


def grad_rosen(x: np.ndarray | Iterable[float], a: float = 1.0, b: float = 100.0) -> np.ndarray:
    """Gradient of the nD Rosenbrock function."""
    x = _as_1d(x)
    n = x.size
    g = np.zeros_like(x, dtype=float)
    # interior points
    g[:-1] += -4.0 * b * (x[1:] - x[:-1] ** 2) * x[:-1] - 2.0 * (a - x[:-1])
    g[1:] += 2.0 * b * (x[1:] - x[:-1] ** 2)
    return g


def hess_rosen(x: np.ndarray | Iterable[float], a: float = 1.0, b: float = 100.0) -> np.ndarray:
    """Hessian of the nD Rosenbrock function (dense)."""
    x = _as_1d(x)
    n = x.size
    H = np.zeros((n, n), dtype=float)
    for i in range(n - 1):
        H[i, i] += 12 * b * x[i] ** 2 - 4 * b * x[i + 1] + 2
        H[i, i + 1] += -4 * b * x[i]
        H[i + 1, i] += -4 * b * x[i]
        H[i + 1, i + 1] += 2 * b
    return H


# -------------------------------------------
# Simple Gradient Descent with backtracking
# -------------------------------------------
@dataclass
class GDResult:
    x: np.ndarray
    f: float
    nit: int
    nfev: int
    njev: int
    success: bool
    message: str
    history: list[float]


def gd_solve(
    x0: Iterable[float],
    a: float = 1.0,
    b: float = 100.0,
    alpha0: float = 1.0,
    beta: float = 0.5,
    c1: float = 1e-4,
    maxiter: int = 5000,
    tol: float = 1e-8,
) -> GDResult:
    """Gradient Descent with Armijo backtracking.

    Parameters
    ----------
    x0 : initial point (1D)
    alpha0 : initial step size
    beta : backtracking reduction factor (0<beta<1)
    c1 : Armijo parameter (small, ~1e-4)
    tol : stop when ||grad||_inf <= tol
    """
    x = _as_1d(x0).copy()
    nfev = njev = 0
    hist = []

    for k in range(1, maxiter + 1):
        fx = rosen(x, a=a, b=b); nfev += 1
        g = grad_rosen(x, a=a, b=b); njev += 1
        hist.append(fx)
        if np.linalg.norm(g, ord=np.inf) <= tol:
            return GDResult(x, fx, k - 1, nfev, njev, True, "Optimality tolerance reached", hist)

        p = -g
        alpha = alpha0
        # Armijo condition
        while True:
            x_new = x + alpha * p
            f_new = rosen(x_new, a=a, b=b); nfev += 1
            if f_new <= fx + c1 * alpha * np.dot(g, p):
                break
            alpha *= beta
            if alpha < 1e-16:
                return GDResult(x, fx, k, nfev, njev, False, "Step size underflow", hist)

        x = x_new

    return GDResult(x, rosen(x, a=a, b=b), maxiter, nfev + 1, njev, False, "Max iterations reached", hist)


# ----------------------------
# BFGS wrapper (SciPy)
# ----------------------------
@dataclass
class BFGSResult:
    x: np.ndarray
    f: float
    nit: int
    nfev: int
    njev: int
    success: bool
    message: str


def bfgs_solve(x0: Iterable[float], a: float = 1.0, b: float = 100.0) -> BFGSResult:
    if not _HAS_SCIPY:
        raise ImportError("SciPy is required for bfgs_solve. Install scipy>=1.5.")

    fun = lambda x: rosen(x, a=a, b=b)
    jac = lambda x: grad_rosen(x, a=a, b=b)
    res = optimize.minimize(fun, np.asarray(x0, dtype=float), jac=jac, method="BFGS", options={"gtol":1e-8, "maxiter":20000})
    return BFGSResult(res.x, float(res.fun), int(res.nit), int(res.nfev), int(res.get("njev", 0) or 0), bool(res.success), str(res.message))


# ----------------------------
# Plotting helpers (2D only)
# ----------------------------

def plot_rosen_contour(xlim=(-2, 2), ylim=(-1, 3), levels: int | Iterable[float] = 50, a: float = 1.0, b: float = 100.0, path: Optional[np.ndarray] = None):
    if not _HAS_MPL:
        raise ImportError("matplotlib is required for plotting")
    x = np.linspace(*xlim, 600)
    y = np.linspace(*ylim, 600)
    X, Y = np.meshgrid(x, y)
    Z = b * (Y - X**2) ** 2 + (a - X) ** 2

    plt.figure(figsize=(6, 5))
    cs = plt.contour(X, Y, Z, levels=levels)
    plt.clabel(cs, inline=True, fontsize=8, fmt="%g")
    plt.plot(a, a**2, "r*", ms=10, label="Minimo")
    if path is not None:
        path = np.asarray(path)
        plt.plot(path[:,0], path[:,1], "k.-", lw=1.2, ms=3, label="Traiettoria")
    plt.title("Rosenbrock (contour)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.show()


# ----------------------------
# Demo CLI
# ----------------------------

def _demo():
    print("Demo Rosenbrock 2D: start at [-1.2, 1.0]")
    x0 = np.array([-1.2, 1.0])

    print("\nGradient Descent:")
    gd_res = gd_solve(x0, alpha0=1.0)
    print(gd_res)

    if _HAS_SCIPY:
        print("\nBFGS (SciPy):")
        bfgs_res = bfgs_solve(x0)
        print(bfgs_res)
    else:
        print("SciPy non disponibile: salta BFGS.")

    # Plot path for GD if 2D and matplotlib available
    if _HAS_MPL:
        # Re-run GD keeping the path
        x = x0.copy()
        path = [x.copy()]
        for _ in range(min(2000, len(gd_res.history))):
            g = grad_rosen(x)
            # quick backtracking step
            p = -g
            alpha = 1.0
            fx = rosen(x)
            while rosen(x + alpha * p) > fx + 1e-4 * alpha * np.dot(g, p):
                alpha *= 0.5
                if alpha < 1e-16:
                    break
            x = x + alpha * p
            path.append(x.copy())
            if np.linalg.norm(grad_rosen(x), np.inf) < 1e-6:
                break
        plot_rosen_contour(path=np.array(path))
    else:
        print("Matplotlib non disponibile: nessun grafico.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Esegui una demo 2D con GD/BFGS e (se possibile) grafico")
    parser.add_argument("--ndim", type=int, default=2, help="Dimensione per test nD")
    args = parser.parse_args()

    if args.demo:
        _demo()
    else:
        n = args.ndim
        x0 = np.linspace(-1.2, 1.0, n)
        print(f"Test nD (n={n}) con GD da x0={x0}")
        res = gd_solve(x0)
        print(res)
