# -*- coding: utf-8 -*-
"""Verifica numerica della nuova sezione del Paper B: dal gradiente al portafoglio addestrato.

Controlla gli enunciati di pubblicazione/paperB_sezione_addestramento.md:
  - Lemma 2.6 (gia' nel manoscritto): nella classe inerte i pesi addestrati sono identici per ogni benchmark;
  - Teorema 4.1: formula del passaggio del benchmark al portafoglio ottimo, -Q Gamma^-1 Q' M;
  - Teorema 4.2: per il peggior eccesso, risposta nulla con un solo sotto-periodo peggiore,
    risposta non nulla e identita' (4.2) con due o piu' sotto-periodi alla pari.

I controlli continuano la serie della suite principale: T13-T22.

Usa gli stessi dati sintetici della suite verifica_teoremi_paperB_v2.py, che NON viene modificata.
Tolleranze dichiarate qui sotto, una per controllo, fissate prima dell'esecuzione.
Scrive pubblicazione/paperB_tabella_addestramento.md (Tabella 2).

Uso:  python pubblicazione/paperB_verifica_addestramento.py
"""
import io
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_uscita = sys.stdout
import verifica_teoremi_paperB_v2 as v   # noqa: E402
sys.stdout = io.TextIOWrapper(os.fdopen(os.dup(1), 'wb'), encoding='utf-8', errors='replace',
                              line_buffering=True)

TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paperB_tabella_addestramento.md')

A = v.rendimenti()
B = v.blocchi()
N, K, TAU = v.N, v.K, v.TAU
GAMMA = 0.4                       # regolarizzatore verso l'equipesato: tiene l'ottimo interno
w_eq = np.ones(N) / N
Q, _ = np.linalg.qr(np.column_stack([np.ones(N), np.eye(N)[:, :N - 1]]))
U = Q[:, 1:]                      # base ortonormale dello spazio tangente {v : 1'v = 0}
z0 = np.linspace(-0.4, 0.6, N)
u0 = v.u_di_w(v.softmax(z0), A, B)
b_base = u0 - np.array([0.012, -0.006, 0.020, -0.011])
direzione = np.array([1.0, -1.0, 0.5, -0.5])
esiti = []
fatti = {}       # numeri citati nel testo del manoscritto: finiscono nella nota della Tabella 2

# Descrizioni per la Tabella 2, con le convenzioni della Tabella 1: formule in LaTeX e nessuna
# barra verticale, che in una cella di tabella Markdown e' un separatore. Le righe stampate a
# video da registra() restano piu' discorsive.
DESCRIZIONI = {
    'T13': 'trained weights identical across three benchmark paths and three optimisers, for two '
           'inert objectives',
    'T14': 'control: a smooth active objective gives different trained weights',
    'T15': 'gradient descent on the scores reaches the interior stationary point',
    'T16': 'formula (4.1) against central differences of the stationary point',
    'T17': 'cross-curvature in $\\mathrm{span}\\{\\mathbf{1}\\}$: zero pass-through although the '
           'weight gradient depends on the benchmark',
    'T18': 'tie at the minimiser: derivative from the system of Appendix A.8 against central '
           'differences',
    'T19': 'identity $(J_{j,\\cdot} - J_{k,\\cdot})\\,\\partial w^{\\ast}/\\partial b = '
           '(e_j - e_k)^{\\top}$ on central differences',
    'T20': 'problem solved anew at each perturbed benchmark: same tied set, same derivative, no '
           'response outside the tie nor to a common shift',
    'T21': 'a single worst sub-period at the minimiser: no response to the benchmark',
    'T22': 'subgradient training on the scores, averaged iterate: $\\ell_1$ distance from the '
           'exact minimiser',
}
IN_LETTERE = {2: 'two', 3: 'three', 4: 'four'}


def registra(nome, ok, enunciato, cosa, tolleranza, scarto):
    esiti.append((nome, bool(ok), enunciato, cosa, tolleranza, scarto))
    print('%-4s %-8s %-18s tol %-8s scarto %-10s %s'
          % (nome, 'PASS' if ok else 'FALLITO', enunciato, tolleranza, scarto, cosa))


# ── gradienti rispetto ai pesi dei tre obiettivi, piu' il regolarizzatore ────────────────────
def g_separabile(w, b):
    return -v.jacobiano(w, A, B).mean(axis=0) + GAMMA * (w - w_eq)


def g_liscio(w, b):
    a = v.u_di_w(w, A, B) - b
    return -(v.sigma(-a / TAU)[:, None] * v.jacobiano(w, A, B)).mean(axis=0) + GAMMA * (w - w_eq)


def g_inerte_ambientale(w, b):
    """L = -media(u - b) + (1'w)^2 somma(b): attivo in coordinate ambientali, inerte per
    l'apprendimento, perche' la parte che contiene b e' un multiplo del vettore di uni."""
    return g_separabile(w, b) + 2.0 * w.sum() * b.sum() * np.ones(N)


def g_peggiore(w, b):
    a = v.u_di_w(w, A, B) - b
    return -v.jacobiano(w, A, B)[int(np.argmin(a))] + GAMMA * (w - w_eq)


# ── tre ottimizzatori del primo ordine sui punteggi z, w = softmax(z) ────────────────────────
def addestra(grad, b, metodo, passi=1500):
    z = z0.copy()
    mom = np.zeros(N)
    m1, m2 = np.zeros(N), np.zeros(N)
    for t in range(1, passi + 1):
        w = v.softmax(z)
        s = v.matrice_S(w) @ grad(w, b)
        if metodo == 'discesa':
            z = z - 2.0 * s
        elif metodo == 'momento':
            mom = 0.9 * mom + s
            z = z - 0.4 * mom
        else:                                              # Adam
            m1 = 0.9 * m1 + 0.1 * s
            m2 = 0.999 * m2 + 0.001 * s * s
            z = z - 0.01 * (m1 / (1 - 0.9 ** t)) / (np.sqrt(m2 / (1 - 0.999 ** t)) + 1e-8)
    return v.softmax(z)


def hess_fd(g, w, h=1e-6):
    H = np.zeros((N, N))
    for i in range(N):
        e = np.zeros(N); e[i] = h
        H[:, i] = (g(w + e) - g(w - e)) / (2 * h)
    return 0.5 * (H + H.T)


def stazionario(grad, b, w=None):
    """Punto stazionario sul simplesso con Newton nelle coordinate ridotte."""
    w = v.softmax(z0) if w is None else w.copy()
    for _ in range(100):
        g = U.T @ grad(w, b)
        if np.abs(g).max() < 1e-14:
            break
        w = w - U @ np.linalg.solve(U.T @ hess_fd(lambda x: grad(x, b), w) @ U, g)
    return w


def derivata_fd(risolvi, b, eps=1e-6):
    D = np.zeros((N, K))
    for l in range(K):
        e = np.zeros(K); e[l] = eps
        D[:, l] = (risolvi(b + e) - risolvi(b - e)) / (2 * eps)
    return D


def main():
    benchmark = [b_base, b_base + 0.01 * direzione, b_base + 0.03 * direzione]

    # ── T13 Lemma 2.6: classe inerte, pesi identici per ogni benchmark ─────────────────
    peggiore = 0.0
    for metodo in ('discesa', 'momento', 'adam'):
        for grad in (g_separabile, g_inerte_ambientale):
            pesi = [addestra(grad, b, metodo) for b in benchmark]
            peggiore = max(peggiore, max(np.abs(pesi[0] - p).max() for p in pesi[1:]))
    registra('T13', peggiore < 1e-12, 'Lemma 2.6',
             'inert objectives: trained weights identical across three benchmarks, three '
             'optimisers, including an ambient-active learning-inert objective', '1e-12',
             '%.1e' % peggiore)

    # ── T14 controllo: un obiettivo attivo produce pesi diversi ───────────────────────────────
    pesi = [addestra(g_liscio, b, 'discesa') for b in benchmark]
    diff = np.abs(pesi[0] - pesi[2]).sum()
    registra('T14', diff > 1e-3, 'Lemma 2.6', 'control: a smooth active objective gives '
             'different trained weights', '>1e-3', '%.2e' % diff)

    # ── T15 Teorema 4.1: la discesa sui punteggi arriva al punto stazionario sul simplesso ────
    w_s = stazionario(g_liscio, b_base)
    w_gd = addestra(g_liscio, b_base, 'discesa', passi=20000)
    d3 = np.abs(w_gd - w_s).sum()
    registra('T15', d3 < 1e-10 and w_s.min() > 0, 'Theorem 4.1',
             'softmax gradient descent reaches the interior stationary point', '1e-10',
             '%.1e' % d3)

    # ── T16 Teorema 4.1: formula (4.1) contro differenze finite del portafoglio ottimo ────────
    a = v.u_di_w(w_s, A, B) - b_base
    J = v.jacobiano(w_s, A, B)
    s1 = v.sigma(-a / TAU)
    M = -((s1 * (1 - s1))[None, :] * J.T) / (K * TAU)        # normalizzazione kappa = tau
    H_T = U.T @ hess_fd(lambda x: g_liscio(x, b_base), w_s) @ U
    D = -U @ np.linalg.solve(H_T, U.T @ M)
    D_fd = derivata_fd(lambda b: stazionario(g_liscio, b, w_s), b_base)
    e4 = np.abs(D - D_fd).max()
    fatti['max_liscio'] = np.abs(D).max()
    registra('T16', e4 < 1e-6 and np.linalg.eigvalsh(H_T).min() > 0, 'Theorem 4.1, (4.1)',
             'pass-through formula against finite differences of the optimum; max entry %.2f'
             % np.abs(D).max(), '1e-6', '%.1e' % e4)

    # ── T17 Teorema 4.1(1): curvatura mista nel sottospazio degli uni -> passaggio nullo ──────
    w_i = stazionario(g_inerte_ambientale, b_base)
    D_i = derivata_fd(lambda b: stazionario(g_inerte_ambientale, b, w_i), b_base)
    e5 = np.abs(D_i).max()
    registra('T17', e5 < 1e-8, 'Theorem 4.1(1)',
             'cross-curvature in span{1}: zero pass-through although the ambient gradient '
             'depends on the benchmark', '1e-8', '%.1e' % e5)

    # ── Teorema 4.2: peggior eccesso ────────────────────────────────────────────────────
    def risolvi_slsqp(b):
        f = lambda x: -x[N] + 0.5 * GAMMA * ((x[:N] - w_eq) ** 2).sum()      # noqa: E731
        cons = [{'type': 'ineq', 'fun': lambda x: v.u_di_w(x[:N], A, B) - b - x[N]},
                {'type': 'eq', 'fun': lambda x: x[:N].sum() - 1.0}]
        x0 = np.append(w_eq, (v.u_di_w(w_eq, A, B) - b).min())
        r = minimize(f, x0, constraints=cons, bounds=[(0, 1)] * N + [(None, None)],
                     method='SLSQP', options={'ftol': 1e-15, 'maxiter': 2000})
        return r.x[:N], r.x[N]

    def F_kkt(x, b, att):
        m = len(att)
        w, t, lam, mu = x[:N], x[N], x[N + 1:N + 1 + m], x[-1]
        Ja = v.jacobiano(w, A, B)[att]
        return np.concatenate([GAMMA * (w - w_eq) - Ja.T @ lam + mu, [lam.sum() - 1.0],
                               v.u_di_w(w, A, B)[att] - b[att] - t, [w.sum() - 1.0]])

    def jac_fd(F, x, h=1e-6):
        Jm = np.zeros((len(x), len(x)))
        for i in range(len(x)):
            e = np.zeros(len(x)); e[i] = h
            Jm[:, i] = (F(x + e) - F(x - e)) / (2 * h)
        return Jm

    def newton_kkt(b, att, x):
        for _ in range(60):
            r = F_kkt(x, b, att)
            if np.abs(r).max() < 1e-14:
                break
            x = x - np.linalg.solve(jac_fd(lambda y: F_kkt(y, b, att), x), r)
        return x

    def ottimo_peggiore(b):
        w, t = risolvi_slsqp(b)
        a_ = v.u_di_w(w, A, B) - b
        att = [k for k in range(K) if a_[k] - a_.min() < 1e-7]
        x = newton_kkt(b, att, np.concatenate([w, [t], np.ones(len(att)) / len(att), [0.0]]))
        return x, att

    def sensibilita(b, x, att):
        Jx = jac_fd(lambda y: F_kkt(y, b, att), x)
        D_ = np.zeros((N, K))
        for l in range(K):
            if l in att:
                rhs = np.zeros(len(x)); rhs[N + 1 + att.index(l)] = 1.0
                D_[:, l] = np.linalg.solve(Jx, rhs)[:N]
        return D_

    # ── T18 due sotto-periodi alla pari: formula, identita' (4.2), invarianze ────────────────────
    x, att = ottimo_peggiore(b_base)
    w_p, lam = x[:N], x[N + 1:N + 1 + len(att)]
    a_p = v.u_di_w(w_p, A, B) - b_base
    regolare = (len(att) >= 2 and lam.min() > 0 and w_p.min() > 0
                and a_p.min() >= a_p[att].min() - 1e-12
                and np.abs(F_kkt(x, b_base, att)).max() < 1e-12)
    D_p = sensibilita(b_base, x, att)
    D_pfd = derivata_fd(lambda b: newton_kkt(b, att, x)[:N], b_base)
    e6 = np.abs(D_p - D_pfd).max()
    fatti.update(n_pari=len(att), nu=lam.copy(), max_pari=np.abs(D_p).max())
    registra('T18', regolare and e6 < 1e-6, 'Theorem 4.2(2)',
             '%d tied sub-periods at the optimum, multipliers %s: sensitivity against finite '
             'differences; max entry %.2f' % (len(att), np.round(lam, 3).tolist(),
                                              np.abs(D_p).max()), '1e-6', '%.1e' % e6)

    Jw = v.jacobiano(w_p, A, B)
    j, k = att[0], att[1]
    atteso = np.zeros(K); atteso[j], atteso[k] = 1.0, -1.0
    e7 = np.abs((Jw[j] - Jw[k]) @ D_pfd - atteso).max()
    registra('T19', e7 < 1e-6, 'Theorem 4.2, (4.2)',
             'identity (J_j - J_k) dw/db = e_j - e_k on finite differences', '1e-6', '%.1e' % e7)

    # T20 e T21 rifanno la soluzione DA ZERO per ogni benchmark perturbato, con l'insieme attivo
    # identificato di nuovo ogni volta. Tenerlo fisso renderebbe il controllo tautologico: il
    # sistema ridotto non contiene i benchmark inattivi per costruzione.
    attivi_visti = []

    def da_zero(b):
        xx, aa = ottimo_peggiore(b)
        attivi_visti.append(tuple(aa))
        return xx[:N]

    D_zero = derivata_fd(da_zero, b_base, eps=1e-5)
    stesso_insieme = all(t == tuple(att) for t in attivi_visti)
    inattivi = [l for l in range(K) if l not in att]
    e8 = max(np.abs(D_zero[:, inattivi]).max(), np.abs(D_zero[:, att].sum(axis=1)).max(),
             np.abs(D_zero - D_p).max())
    registra('T20', stesso_insieme and e8 < 1e-5, 'Theorem 4.2(2)',
             'full re-solve with the tied set re-identified: it persists, there is no '
             'response to sub-periods that are not tied nor to a common shift of the tied ones', '1e-5',
             '%.1e' % e8)

    # ── T21 un solo sotto-periodo peggiore: risposta nulla ──────────────────────────────────────
    b_uno = b_base + np.array([0.0, 0.02, 0.0, 0.0])
    x1, att1 = ottimo_peggiore(b_uno)
    attivi_visti.clear()
    D_1 = derivata_fd(da_zero, b_uno, eps=1e-5)
    e9 = np.abs(D_1).max()
    registra('T21', len(att1) == 1 and x1[:N].min() > 0 and e9 < 1e-7
             and all(t == tuple(att1) for t in attivi_visti), 'Theorem 4.2(1)',
             'a single worst sub-period at the optimum, full re-solve: the trained portfolio '
             'does not respond to the benchmark', '1e-7', '%.1e' % e9)

    # ── T22 l'addestramento col sottogradiente si avvicina all'ottimo esatto ─────────────────
    peggio = 0.0
    for b, wstar in ((b_base, w_p), (b_uno, x1[:N])):
        z = z0.copy(); media = np.zeros(N); n = 0
        for i in range(1, 20001):
            w = v.softmax(z)
            z = z - (2.0 / np.sqrt(i)) * (v.matrice_S(w) @ g_peggiore(w, b))
            if i > 10000:
                media += w; n += 1
        peggio = max(peggio, np.abs(media / n - wstar).sum())
    registra('T22', peggio < 5e-2, 'Remark 4.2.1',
             'subgradient training on the scores, averaged iterate: L1 distance from the exact '
             'optimum, both cases', '5e-2', '%.1e' % peggio)

    n_ok = sum(1 for e in esiti if e[1])
    print('\n%d controlli su %d superati' % (n_ok, len(esiti)))

    righe = ['**Table 2.** Numerical verification of Section 4. Synthetic panel and seed of '
             'Table 1, with a quadratic term of weight %.1f towards equal weights that keeps the '
             'stationary points in the interior of the simplex. Tolerances are declared per test '
             'and were fixed before the tests were run.' % GAMMA, '',
             '| Test | Statement | What is checked | Tolerance | Discrepancy | Result |',
             '|---|---|---|---|---|---|']
    for nome, ok, enunciato, _cosa, tol, scarto in esiti:
        celle = [nome, enunciato, DESCRIZIONI[nome], tol, scarto, 'pass' if ok else 'FAIL']
        for c in celle:
            assert '|' not in c, 'la cella "%s" contiene una barra verticale' % c
        righe.append('| ' + ' | '.join(celle) + ' |')
    # i numeri che il testo del manoscritto cita stanno qui, scritti dallo script: se il testo
    # e la nota divergono, fa fede la nota
    righe += ['', '*Note.* At the base benchmark %s sub-periods tie at the minimiser, with weights '
                  '$\\nu = (%s)$. The largest entry of $\\partial w^{\\ast}/\\partial b$ is $%.2f$ at '
                  'the tie and $%.2f$ for the smooth objective of T16. Test T22 illustrates '
                  'Remark 4.2.1; its tolerance is not comparable with the others.'
                  % (IN_LETTERE.get(fatti['n_pari'], str(fatti['n_pari'])),
                     ', '.join('%.3f' % x for x in fatti['nu']), fatti['max_pari'],
                     fatti['max_liscio'])]
    open(TAB, 'w', encoding='utf-8').write('\n'.join(righe) + '\n')
    print('scritta %s' % os.path.relpath(TAB))
    return 0 if n_ok == len(esiti) else 1


if __name__ == '__main__':
    sys.exit(main())
