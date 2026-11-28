"""Meta-aprendices derivados de `bstacking` (núcleo propio en NumPy/CuPy vía `xp`; sin sklearn.linear_model/tree/ensemble).

Entrada X = [z (24 márgenes estandarizados) | S (9 laterales: EXT_SOURCE_1/2/3, AMT_CREDIT, AMT_INCOME_TOTAL,
AMT_ANNUITY, thin file, tasa de faltantes por fila, algún EXT_SOURCE faltante)].
Convención de penalización (la de superlearner.logistica): pérdida = Σ log-loss + ½ Σ λ_j θ_j², así λ_w = 1
reproduce `bstacking`. Newton/IRLS con búsqueda lineal por mitades, parada por cambio relativo de pérdida < 1e-7
o 100 iteraciones. Gram por bloques en float64 (GPU), almacenamiento de diseños grandes en float32.
"""
import os
import sys
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbdt import xp  # noqa: E402  (cupy con tope de pool al 80 %, o numpy)

NM = 24
BLOQUE = 65536
MEM = {"pico": 0}


def _np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _mem():
    if xp is not np:
        MEM["pico"] = max(MEM["pico"], xp.get_default_memory_pool().total_bytes())


def _sig(e):
    return 1.0 / (1.0 + xp.exp(-e))


def _ll(eta, y, sw):
    return float(xp.sum(sw * (xp.maximum(eta, 0) + xp.log1p(xp.exp(-xp.abs(eta))) - y * eta)))


def irls(D, y, pen, off=None, sw=None, th0=None, max_it=100, tol=1e-7):
    """Logística penalizada por Newton. D (n,p) en xp (float32/64), y, pen (p,), off (n,), sw (n,)."""
    n, p = D.shape
    y = xp.asarray(y, dtype=xp.float64)
    pen = xp.asarray(pen, dtype=xp.float64)
    off = xp.zeros(n) if off is None else off
    sw = xp.ones(n) if sw is None else sw
    th = xp.zeros(p) if th0 is None else xp.asarray(th0, dtype=xp.float64).copy()

    def eta_de(t):
        return xp.concatenate([D[i:i + BLOQUE].astype(xp.float64) @ t for i in range(0, n, BLOQUE)]) + off

    def perdida(eta, t):
        return _ll(eta, y, sw) + 0.5 * float(xp.sum(pen * t * t))

    eta = eta_de(th)
    f = perdida(eta, th)
    for _ in range(max_it):
        pr = _sig(eta)
        W = sw * pr * (1 - pr)
        r = sw * (y - pr)
        H = xp.diag(pen)
        g = -pen * th
        for i in range(0, n, BLOQUE):
            Db = D[i:i + BLOQUE].astype(xp.float64)
            H += (Db * W[i:i + BLOQUE, None]).T @ Db
            g += Db.T @ r[i:i + BLOQUE]
        paso = xp.linalg.solve(H + 1e-10 * xp.eye(p), g)
        t = 1.0
        while True:
            th_n = th + t * paso
            eta_n = eta_de(th_n)
            f_n = perdida(eta_n, th_n)
            if f_n <= f + 1e-12 * abs(f) or t < 1e-6:
                break
            t *= 0.5
        cambio = abs(f - f_n) / max(abs(f), 1e-12)
        th, eta, f = th_n, eta_n, f_n
        _mem()
        if cambio < tol:
            break
    return th


def _diseno(*bloques):
    return xp.concatenate([xp.asarray(b, dtype=xp.float32) for b in bloques], axis=1)


def _onehot(r, R):
    O = xp.zeros((len(r), R), dtype=xp.float32)
    O[xp.arange(len(r)), xp.asarray(r)] = 1
    return O


def _regional(Z1, r, R):
    """[onehot_r ⊗ Z1] (n, R·q)."""
    O = _onehot(r, R)
    return (O[:, :, None] * Z1[:, None, :]).reshape(len(r), -1)


def bstack(Z, y, lam_w):
    """Base `bstacking`: logística L2 sobre [1, z]; devuelve θ = (b, w) en xp."""
    Zg = xp.asarray(Z)
    D = _diseno(xp.ones((len(y), 1)), Zg)
    pen = np.r_[1e-8, np.full(Z.shape[1], lam_w)]
    return irls(D, y, pen)


# ---------------------------------------------------------------- árbol de regresión propio
class ArbolReg:
    """Árbol de regresión (SSE) sobre 32 cubetas por cuantiles; NaN va a la cubeta 0 (rama izquierda)."""

    def __init__(self, prof, hoja_min):
        self.prof, self.hoja_min = prof, hoja_min

    def _bins(self, S):
        B = np.zeros(S.shape, dtype=np.int16)
        for j in range(S.shape[1]):
            v = S[:, j]
            ok = ~np.isnan(v)
            B[ok, j] = 1 + np.searchsorted(self.umb[j], v[ok], side="right")
        return B

    def fit(self, S, r):
        self.umb = []
        for j in range(S.shape[1]):
            v = S[~np.isnan(S[:, j]), j]
            self.umb.append(np.unique(np.quantile(v, np.arange(1, 32) / 32)))
        B = self._bins(S)
        n = len(r)
        nmin = int(np.ceil(self.hoja_min * n))
        self.nodos = []  # (feature, bin_corte, izq, der) o hoja id
        self.n_hojas = 0

        def crecer(idx, d):
            mejor = None
            if d < self.prof and len(idx) >= 2 * nmin:
                rr = r[idx]
                tot, cnt_t = rr.sum(), len(idx)
                for j in range(S.shape[1]):
                    s = np.bincount(B[idx, j], weights=rr, minlength=34)
                    c = np.bincount(B[idx, j], minlength=34)
                    cs, cc = np.cumsum(s)[:-1], np.cumsum(c)[:-1]
                    ok = (cc >= nmin) & (cnt_t - cc >= nmin)
                    if not ok.any():
                        continue
                    gan = np.where(ok, cs ** 2 / np.maximum(cc, 1) + (tot - cs) ** 2 / np.maximum(cnt_t - cc, 1), -np.inf)
                    t = int(np.argmax(gan))
                    if mejor is None or gan[t] > mejor[0]:
                        mejor = (gan[t], j, t)
            k = len(self.nodos)
            if mejor is None:
                self.nodos.append(("hoja", self.n_hojas))
                self.n_hojas += 1
                return k
            _, j, t = mejor
            self.nodos.append(None)
            izq = crecer(idx[B[idx, j] <= t], d + 1)
            der = crecer(idx[B[idx, j] > t], d + 1)
            self.nodos[k] = (j, t, izq, der)
            return k

        crecer(np.arange(n), 0)
        return self

    def apply(self, S):
        B = self._bins(S)
        out = np.zeros(len(S), dtype=np.int64)

        def bajar(k, idx):
            nd = self.nodos[k]
            if nd[0] == "hoja":
                out[idx] = nd[1]
                return
            j, t, izq, der = nd
            m = B[idx, j] <= t
            bajar(izq, idx[m])
            bajar(der, idx[~m])

        bajar(0, np.arange(len(S)))
        return out


# ---------------------------------------------------------------- utilidades de las laterales
def _crudas6(S, ref=None):
    """6 variables con log1p en montos, estandarizadas con (mu, sd) del entrenamiento; NaN → 0 (la media)."""
    A = S[:, :6].copy()
    A[:, 3:6] = np.log1p(np.maximum(A[:, 3:6], 0))
    if ref is None:
        ref = (np.nanmean(A, 0), np.nanstd(A, 0) + 1e-9)
    A = np.nan_to_num((A - ref[0]) / ref[1], nan=0.0)
    return A, ref


def _u(Z):
    q75, q25 = xp.percentile(Z, 75, axis=1), xp.percentile(Z, 25, axis=1)
    return xp.stack([Z.std(1), xp.abs(Z.mean(1)), q75 - q25], 1)


class _Base(BaseEstimator, ClassifierMixin):
    def _xy(self, X, y=None):
        Z = xp.asarray(np.ascontiguousarray(X[:, :NM]), dtype=xp.float64)
        S = np.asarray(X[:, NM:], dtype=np.float64)
        if y is not None:
            self.classes_ = np.array([0, 1])
            return Z, S, xp.asarray(np.asarray(y), dtype=xp.float64)
        return Z, S

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self._prob_logit(X)))
        return np.column_stack([1 - p, p])

    def _prob_logit(self, X):
        return self.decision_function(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class Bstacking(_Base):
    """Referencia: `bstacking` (#15)."""

    def __init__(self, lam_w=1.0):
        self.lam_w = lam_w

    def fit(self, X, y):
        Z, S, yy = self._xy(X, y)
        self.th_ = bstack(Z, yy, self.lam_w)
        return self

    def decision_function(self, X):
        Z, _ = self._xy(X)
        return _np(self.th_[0] + Z @ self.th_[1:])


# ---------------------------------------------------------------- #1, #3, #4, #9: regiones
class Regiones(_Base):
    """#1 regiones por árbol con encogimiento jerárquico (gamma=0); #4 con desacuerdo (gamma=True);
    #3 regiones de negocio fijas (fijas='ab'|'abc'); #9 LMT sobre márgenes (independiente=True)."""

    def __init__(self, prof=2, hoja_min=0.1, lam_w=1.0, lam_d=10.0, lam_g=10.0, gamma=False, fijas=None,
                 independiente=False):
        self.prof, self.hoja_min, self.lam_w, self.lam_d, self.lam_g = prof, hoja_min, lam_w, lam_d, lam_g
        self.gamma, self.fijas, self.independiente = gamma, fijas, independiente

    def _regiones(self, S):
        if self.fijas:
            r = S[:, 6].astype(int) * 2 + (S[:, 7] > self.med_).astype(int)
            if self.fijas == "abc":
                r = r * 2 + S[:, 8].astype(int)
            return r
        return self.arbol_.apply(S[:, :6])

    def _D(self, Z, S):
        n = Z.shape[0]
        Z1 = xp.concatenate([xp.ones((n, 1)), Z], 1)
        r = self._regiones(S)
        partes = [] if self.independiente else [Z1]
        partes.append(_regional(Z1.astype(xp.float32), r, self.R_))
        if self.gamma:
            U = (_u(Z) - self.mu_u_) / self.sd_u_
            partes += [(Z[:, :, None] * U[:, None, :]).reshape(n, -1), U]
        return _diseno(*partes)

    def fit(self, X, y):
        Z, S, yy = self._xy(X, y)
        if self.fijas:
            self.med_ = float(np.median(S[:, 7]))
            self.R_ = 8 if self.fijas == "abc" else 4
            th0 = bstack(Z, yy, self.lam_w)
        else:
            th0 = bstack(Z, yy, self.lam_w)
            res = _np(yy - _sig(th0[0] + Z @ th0[1:]))
            self.arbol_ = ArbolReg(self.prof, self.hoja_min).fit(S[:, :6], res)
            self.R_ = self.arbol_.n_hojas
        if self.gamma:
            U = _u(Z)
            self.mu_u_, self.sd_u_ = U.mean(0), U.std(0) + 1e-9
        q = NM + 1
        if self.independiente:
            pen = np.tile(np.r_[1e-8, np.full(NM, self.lam_w)], self.R_)
            ini = xp.tile(th0, self.R_)
        else:
            pen = np.r_[1e-8, np.full(NM, self.lam_w), np.full(q * self.R_, self.lam_d)]
            ini = xp.concatenate([th0, xp.zeros(q * self.R_)])
        if self.gamma:
            pen = np.r_[pen, np.full(NM * 3, self.lam_g), np.full(3, 1e-6)]
            ini = xp.concatenate([ini, xp.zeros(NM * 3 + 3)])
        self.th_ = irls(self._D(Z, S), yy, pen, th0=ini)
        return self

    def decision_function(self, X):
        Z, S = self._xy(X)
        D = self._D(Z, S)
        return _np(xp.concatenate([D[i:i + BLOQUE].astype(xp.float64) @ self.th_ for i in range(0, len(D), BLOQUE)]))


# ---------------------------------------------------------------- #2: desacuerdo
class Desacuerdo(_Base):
    def __init__(self, lam_w=1.0, lam_g=10.0):
        self.lam_w, self.lam_g = lam_w, lam_g

    def _D(self, Z):
        n = Z.shape[0]
        U = (_u(Z) - self.mu_u_) / self.sd_u_
        return _diseno(xp.ones((n, 1)), Z, (Z[:, :, None] * U[:, None, :]).reshape(n, -1), U)

    def fit(self, X, y):
        Z, S, yy = self._xy(X, y)
        U = _u(Z)
        self.mu_u_, self.sd_u_ = U.mean(0), U.std(0) + 1e-9
        th0 = bstack(Z, yy, self.lam_w)
        pen = np.r_[1e-8, np.full(NM, self.lam_w), np.full(NM * 3, self.lam_g), np.full(3, 1e-6)]
        self.th_ = irls(self._D(Z), yy, pen, th0=xp.concatenate([th0, xp.zeros(NM * 3 + 3)]))
        return self

    def decision_function(self, X):
        Z, _ = self._xy(X)
        return _np(self._D(Z).astype(xp.float64) @ self.th_)


# ---------------------------------------------------------------- #5, #6: objetivo por pares
class Pares(_Base):
    """#5 (regiones=False) y #6 (regiones=True): log(1+exp(−(s_i−s_j))) sobre M pares (pos, neg) muestreados con
    semilla fija, escalada por N/M para que λ tenga la escala de la log-loss puntual; Platt en el entrenamiento."""

    def __init__(self, M=500000, lam_w=1.0, lam_d=10.0, regiones=False, prof=2, hoja_min=0.1, semilla=0):
        self.M, self.lam_w, self.lam_d, self.regiones = M, lam_w, lam_d, regiones
        self.prof, self.hoja_min, self.semilla = prof, hoja_min, semilla

    def _X(self, Z, S):
        if not self.regiones:
            return Z.astype(xp.float32)
        r = self.arbol_.apply(S[:, :6])
        return _diseno(Z, _regional(Z.astype(xp.float32), r, self.R_))

    def _s(self, Xd):
        return xp.concatenate([Xd[i:i + BLOQUE].astype(xp.float64) @ self.th_ for i in range(0, len(Xd), BLOQUE)])

    def fit(self, X, y):
        Z, S, yy = self._xy(X, y)
        th0 = bstack(Z, yy, self.lam_w)
        ini = th0[1:]
        pen = np.full(NM, self.lam_w)
        if self.regiones:
            res = _np(yy - _sig(th0[0] + Z @ th0[1:]))
            self.arbol_ = ArbolReg(self.prof, self.hoja_min).fit(S[:, :6], res)
            self.R_ = self.arbol_.n_hojas
            pen = np.r_[pen, np.full(NM * self.R_, self.lam_d)]
            ini = xp.concatenate([ini, xp.zeros(NM * self.R_)])
        Xd = self._X(Z, S)
        yn = _np(yy)
        rng = np.random.default_rng(self.semilla)
        ip = rng.choice(np.where(yn == 1)[0], int(self.M))
        ineg = rng.choice(np.where(yn == 0)[0], int(self.M))
        Dp = xp.empty((int(self.M), Xd.shape[1]), dtype=xp.float32)
        for i in range(0, int(self.M), BLOQUE):
            Dp[i:i + BLOQUE] = Xd[xp.asarray(ip[i:i + BLOQUE])] - Xd[xp.asarray(ineg[i:i + BLOQUE])]
        escala = len(yn) / self.M
        self.th_ = irls(Dp, xp.ones(int(self.M)), pen, sw=xp.full(int(self.M), escala), th0=ini)
        del Dp
        s = self._s(Xd)
        self.platt_ = irls(_diseno(xp.ones((len(s), 1)), s[:, None]), yy, np.r_[1e-8, 1e-8])
        return self

    def decision_function(self, X):
        Z, S = self._xy(X)
        return _np(self._s(self._X(Z, S)))

    def _prob_logit(self, X):
        s = self.decision_function(X)
        a = _np(self.platt_)
        return a[0] + a[1] * s


# ---------------------------------------------------------------- #7: boosting en el espacio de modelos
class BoostModelos(_Base):
    """F0 = 0; en cada paso, coordenada (intercepto o miembro) con mayor |∂ log-loss/∂coef|, paso de Newton
    amortiguado ν·Δ_k. Parada temprana por log-loss en una validación interna del 20 % (semilla 0); luego se
    reajusta con todo el entrenamiento y el número de pasos elegido."""

    def __init__(self, nu=0.3, T_max=2000, paciencia=100, semilla=0):
        self.nu, self.T_max, self.paciencia, self.semilla = nu, T_max, paciencia, semilla

    @staticmethod
    def _correr(Z1, y, nu, T, Zv=None, yv=None, paciencia=100):
        c = xp.zeros(Z1.shape[1])
        F = xp.zeros(len(y))
        Z2 = Z1 * Z1
        hist, mejor, t_mejor, Fv = [], np.inf, 0, None
        if Zv is not None:
            Fv = xp.zeros(len(yv))
        for t in range(T):
            p = _sig(F)
            g = Z1.T @ (p - y)
            h = Z2.T @ (p * (1 - p)) + 1e-12
            k = int(xp.argmax(xp.abs(g)))
            delta = -nu * float(g[k] / h[k])
            c[k] += delta
            F += delta * Z1[:, k]
            hist.append(_ll(F, y, 1.0))
            if Zv is not None:
                Fv += delta * Zv[:, k]
                lv = _ll(Fv, yv, 1.0)
                if lv < mejor - 1e-9:
                    mejor, t_mejor = lv, t + 1
                elif t + 1 - t_mejor >= paciencia:
                    break
        return c, hist, t_mejor

    def fit(self, X, y):
        Z, S, yy = self._xy(X, y)
        Z1 = xp.concatenate([xp.ones((len(yy), 1)), Z], 1)
        yn = _np(yy)
        rng = np.random.default_rng(self.semilla)
        iv = np.zeros(len(yn), bool)
        for cl in (0, 1):
            j = np.where(yn == cl)[0]
            iv[rng.choice(j, int(0.2 * len(j)), replace=False)] = True
        a, v = xp.asarray(~iv), xp.asarray(iv)
        _, _, t_m = self._correr(Z1[a], yy[a], self.nu, int(self.T_max), Z1[v], yy[v], self.paciencia)
        self.T_ = max(t_m, 1)
        self.c_, hist, _ = self._correr(Z1, yy, self.nu, self.T_)
        h = np.array(hist)
        self.violaciones_monotonia_ = int((np.diff(h) > 1e-9 * np.abs(h[1:])).sum())
        _mem()
        return self

    def decision_function(self, X):
        Z, _ = self._xy(X)
        return _np(self.c_[0] + Z @ self.c_[1:])


# ---------------------------------------------------------------- #8: mezcla de expertos lineal
class MezclaExpertos(_Base):
    def __init__(self, G=2, lam_e=10.0, lam_w=1.0, n_inic=5, max_em=50):
        self.G, self.lam_e, self.lam_w, self.n_inic, self.max_em = G, lam_e, lam_w, n_inic, max_em

    def _gate(self, Xg, V):
        E = Xg @ V                      # (n, G); columna 0 de referencia
        E = E - E.max(1, keepdims=True)
        P = xp.exp(E)
        return P / P.sum(1, keepdims=True)

    def _fit_gate(self, Xg, Rr, V, pasos=3, ridge=1e-3):
        G, q = V.shape[1], Xg.shape[1]
        for _ in range(pasos):
            P = self._gate(Xg, V)
            g = xp.concatenate([Xg.T @ (Rr[:, a] - P[:, a]) - ridge * V[:, a] for a in range(1, G)])
            H = xp.zeros(((G - 1) * q, (G - 1) * q))
            for a in range(1, G):
                for b in range(a, G):
                    w = P[:, a] * ((a == b) - P[:, b])
                    blk = (Xg * w[:, None]).T @ Xg
                    H[(a - 1) * q:a * q, (b - 1) * q:b * q] = blk
                    H[(b - 1) * q:b * q, (a - 1) * q:a * q] = blk
            H += ridge * xp.eye(len(H))
            paso = xp.linalg.solve(H, g)
            V = V.copy()
            for a in range(1, G):
                V[:, a] += paso[(a - 1) * q:a * q]
        return V

    def _em(self, Z, D, off, Xg, yy, sem):
        n, G = len(yy), self.G
        rng = np.random.default_rng(sem)
        Rr = xp.asarray(rng.dirichlet(np.ones(G), n))
        V = xp.zeros((Xg.shape[1], G))
        pen = np.r_[1e-8, np.full(NM, self.lam_e)]
        TH = [xp.zeros(NM + 1) for _ in range(G)]
        ll_ant = -np.inf
        for _ in range(self.max_em):
            TH = [irls(D, yy, pen, off=off, sw=Rr[:, g], th0=TH[g], max_it=3) for g in range(G)]
            V = self._fit_gate(Xg, Rr, V)
            P = self._gate(Xg, V)
            Pg = xp.stack([_sig(off + D.astype(xp.float64) @ TH[g]) for g in range(G)], 1)
            lik = xp.where(yy[:, None] == 1, Pg, 1 - Pg) * P + 1e-300
            ll = float(xp.log(lik.sum(1)).sum())
            Rr = lik / lik.sum(1, keepdims=True)
            if abs(ll - ll_ant) < 1e-6 * abs(ll):
                break
            ll_ant = ll
        return ll, TH, V

    def fit(self, X, y):
        Z, S, yy = self._xy(X, y)
        th0 = bstack(Z, yy, self.lam_w)
        self.th0_ = th0
        A, self.ref_ = _crudas6(S)
        Xg = xp.asarray(np.c_[np.ones(len(A)), A])
        D = _diseno(xp.ones((len(yy), 1)), Z)
        off = Z @ th0[1:]
        mejor = None
        for s in range(self.n_inic):
            r = self._em(Z, D, off, Xg, yy, s)
            if mejor is None or r[0] > mejor[0]:
                mejor = r
        self.ll_, self.TH_, self.V_ = mejor
        _mem()
        return self

    def decision_function(self, X):
        Z, S = self._xy(X)
        A, _ = _crudas6(S, self.ref_)
        Xg = xp.asarray(np.c_[np.ones(len(A)), A])
        P = self._gate(Xg, self.V_)
        off = Z @ self.th0_[1:]
        p = sum(P[:, g] * _sig(off + self.TH_[g][0] + Z @ self.TH_[g][1:]) for g in range(self.G))
        p = xp.clip(p, 1e-12, 1 - 1e-12)
        return _np(xp.log(p / (1 - p)))


# ---------------------------------------------------------------- #10: stacking local por núcleo con anclas
def kmeans(A, k, iters=30, semilla=0):
    rng = np.random.default_rng(semilla)
    C = A[xp.asarray(rng.choice(len(A), k, replace=False))].copy()
    for _ in range(iters):
        d = (A * A).sum(1)[:, None] - 2 * A @ C.T + (C * C).sum(1)[None, :]
        lab = xp.argmin(d, 1)
        for j in range(k):
            m = lab == j
            if int(m.sum()) > 0:
                C[j] = A[m].mean(0)
    return C


class AnclasNucleo(_Base):
    def __init__(self, A=32, h=1.0, lam=10.0, lam_w=1.0, semilla=0):
        self.A, self.h, self.lam, self.lam_w, self.semilla = A, h, lam, lam_w, semilla

    def _K(self, Xa):
        d = (Xa * Xa).sum(1)[:, None] - 2 * Xa @ self.C_.T + (self.C_ * self.C_).sum(1)[None, :]
        return xp.exp(-xp.maximum(d, 0) / (2 * self.h ** 2))

    def fit(self, X, y):
        Z, S, yy = self._xy(X, y)
        th0 = bstack(Z, yy, self.lam_w)
        self.th0_ = th0
        A, self.ref_ = _crudas6(S)
        Xa = xp.asarray(A)
        self.C_ = kmeans(Xa, int(self.A), semilla=self.semilla)
        K = self._K(Xa)
        D = _diseno(xp.ones((len(yy), 1)), Z)
        off = th0[0] + Z @ th0[1:]
        pen = np.r_[self.lam, np.full(NM, self.lam)]
        self.TH_ = xp.zeros((int(self.A), NM + 1))
        for a in range(int(self.A)):
            m = K[:, a] > 1e-4
            if int(m.sum()) < 50:
                continue
            self.TH_[a] = irls(D[m], yy[m], pen, off=off[m], sw=K[m, a])
        _mem()
        return self

    def decision_function(self, X):
        Z, S = self._xy(X)
        A, _ = _crudas6(S, self.ref_)
        K = self._K(xp.asarray(A))
        top = xp.argsort(-K, 1)[:, :3]
        Kt = xp.take_along_axis(K, top, 1)
        alfa = Kt / xp.maximum(Kt.sum(1, keepdims=True), 1e-300)
        alfa = xp.where(Kt.sum(1, keepdims=True) > 0, alfa, 0)
        Tm = (alfa[:, :, None] * self.TH_[top]).sum(1)      # (n, 25) desviaciones mezcladas
        return _np(self.th0_[0] + Tm[:, 0] + (Z * (self.th0_[1:] + Tm[:, 1:])).sum(1))
