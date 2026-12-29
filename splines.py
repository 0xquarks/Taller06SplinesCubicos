import numpy as np
import matplotlib.pyplot as plt

def evaluar_spline(xs, a, b, c, d, x):
    """Evalúa en x el spline con nodos xs y coeficientes a, b, c, d (arreglos)."""
    xs = np.array(xs)
    j = np.clip(np.searchsorted(xs, x) - 1, 0, len(a) - 1)   # tramo de cada x
    dx = x - xs[j]
    return a[j] + b[j]*dx + c[j]*dx**2 + d[j]*dx**3

def derivadas_tramo(xs, b, c, d, j, x):
    dx = x - xs[j]
    s_prima = b[j] + (2 * c[j] * dx) + (3 * d[j] * dx**2)
    s_biprima = 2 * c[j] + 6 * d[j] * dx
    return s_prima, s_biprima

def lagrange(xs, ys, x):
    n = len(xs)
    P = 0.0
    for k in range(n):
        L = 1.0
        for i in range(n):
          if i != k:
            L = L * (x - xs[i]) / (xs[k] - xs[i])
        P = P + ys[k] * L
    return P

def f(x):
    return x**3 - 5

def parteB():
    xs = [0, 1, 2]
    ys = [-5, -4, 3]
    a = np.array([-5, -4])
    b = np.array([-0.5, 4])
    c = np.array([0, 4.5])
    d = np.array([1.5, -1.5])

    res = evaluar_spline(xs, a, b, c, d, 1.5)
    print(res)

    x = 1

    S0_prima_1, S0_biprima_1 = derivadas_tramo(xs, b, c, d, j=0, x=x)
    S1_prima_1, S1_biprima_1 = derivadas_tramo(xs, b, c, d, j=1, x=x)
    
    print(f"S0'(1)  = {S0_prima_1}")
    print(f"S1'(1)  = {S1_prima_1}")
    print(f"S0''(1) = {S0_biprima_1}")
    print(f"S1''(1) = {S1_biprima_1}")

    print(f"P(0.5) = {lagrange(xs, ys, 0.5):.4f}")
    print(f"S(0.5) = {evaluar_spline(xs, a, b, c, d, 0.5):.4f}")

    x = np.linspace(0, 2, 1001)
    fx = f(x)
    Sx = evaluar_spline(xs, a, b, c, d, x)
    Px = lagrange(xs, ys, x)

    err_P = np.max(np.abs(fx - Px))
    err_S = np.max(np.abs(fx - Sx))
    print(f"Max error Lagrange: {err_P:.4f}")
    print(f"Max error Spline:   {err_S:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)

    ax1.plot(x, fx, label="f(x) = x^3 - 5", linewidth=2)
    ax1.plot(x, Px, "--", label="Lagrange P(x)", linewidth=1.8)
    ax1.plot(x, Sx, "-.", label="Spline natural S(x)", linewidth=1.8)
    ax1.scatter(xs, ys, color="black", zorder=5, label="Nodos")
    ax1.set_title("(a) Funciones")
    ax1.set_ylabel("y")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(x, np.abs(fx - Sx), label="|f - S|", linewidth=1.8)
    ax2.plot(x, np.abs(fx - Px), label="|f - P|", linewidth=1.8)
    ax2.set_title("(b) Error absoluto")
    ax2.set_xlabel("x")
    ax2.set_ylabel("Error")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("comparacion_spline_lagrange.png", dpi=300, bbox_inches="tight")
    #plt.show()

def spline_natural(xs, ys):
    """Coeficientes a, b, c, d del spline cúbico natural (algoritmo 3.4)."""
    n = len(xs) - 1                  # número de tramos
    a = np.array(ys, dtype=float)

    # Paso 1
    h = np.zeros(n)
    for i in range(n):
        h[i] = xs[i + 1] - xs[i]

    # Paso 2
    alpha = np.zeros(n)
    for i in range(1, n):
        alpha[i] = (3/h[i])*(a[i + 1] - a[i]) - (3/h[i - 1])*(a[i] - a[i - 1])

    # Paso 3
    l = np.ones(n)
    mu = np.zeros(n)
    z = np.zeros(n)
    for i in range(1, n):
        l[i] = 2*(xs[i + 1] - xs[i - 1]) - h[i - 1]*mu[i - 1]
        mu[i] = h[i]/l[i]
        z[i] = (alpha[i] - h[i - 1]*z[i - 1])/l[i]

    # Paso 4
    b = np.zeros(n)
    c = np.zeros(n + 1)              # incluye c_n = 0
    d = np.zeros(n)
    for j in range(n - 1, -1, -1):
        c[j] = z[j] - mu[j]*c[j + 1]
        b[j] = (a[j + 1] - a[j])/h[j] - h[j]*(c[j + 1] + 2*c[j])/3
        d[j] = (c[j + 1] - c[j])/(3*h[j])

    return a[:n], b, c[:n], d

def f(x):
    return 1.0 / (1.0 + x**2)

def marea(t):
    return np.cos(2*np.pi*t/12.42) + 0.3*np.cos(2*np.pi*t/12)

def parteC():
    xs = [-30, -16, -7, 6, 20]
    ys = [17, 15, 10, 7, 12]
    a, b, c, d = spline_natural(xs, ys)

    print(f"c1, c2, c3 = {c[1]:.6f}, {c[2]:.6f}, {c[3]:.6f}")
    print(f"S(0) = {evaluar_spline(xs, a, b, c, d, 0):.4f}")

    x = np.linspace(-5, 5, 1001)
    fx = f(x)

    for n in [12, 24]:
        xs = np.linspace(-5, 5, n + 1)
        ys = f(xs)

        a, b, c, d = spline_natural(xs, ys)
        Sx = evaluar_spline(xs, a, b, c, d, x)
        Px = lagrange(xs, ys, x)

        err_S = np.max(np.abs(fx - Sx))
        err_P = np.max(np.abs(fx - Px))

        print(f"n = {n}:")
        print(f"Max error Spline: {err_S:.3}")
        print(f"Max error Lagrange: {err_P:.4}")

    ts = np.arange(0, 721)               # una medición por hora
    ys = marea(ts)
    t = np.linspace(0, 720, 43201)       # un valor por minuto

    a, b, c, d = spline_natural(ts, ys)
    S = evaluar_spline(ts, a, b, c, d, t)

    error = np.abs(marea(t) - S)
    m = (t >= 24) & (t <= 696)

    err_total = np.max(error)
    err_interior = np.max(error[m])

    print(f"Error máximo en [0, 720] (3 cifras sig.):   {err_total:.3g} m")
    print(f"Error máximo en [24, 696] (3 cifras sig.):  {err_interior:.3g} m")

    plt.figure(figsize=(10, 4.8))
    plt.semilogy(t, error, linewidth=0.9, label=r"$|h(t) - S(t)|$")
    plt.axvline(24, color="red", linestyle="--", linewidth=1, label="t = 24 h / t = 696 h")
    plt.axvline(696, color="red", linestyle="--", linewidth=1)
    plt.title("Error absoluto del spline cúbico natural (30 días)")
    plt.xlabel("Tiempo t (horas)")
    plt.ylabel("Error absoluto (m)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("grafica2_error_marea.png", dpi=300, bbox_inches="tight")

if __name__ == "__main__":
    parteB()
    parteC()
