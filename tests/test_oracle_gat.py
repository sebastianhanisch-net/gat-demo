"""Unabhängige Orakel für das GAT: Schleifen-Referenz der Aufmerksamkeitsschichten (zwei Schichten, mehrere Köpfe, isolierte Knoten), Permutations-Äquivarianz, Verlust und alle sechs Gradientengruppen gegen
zentrale Differenzen auf Zufallsinstanzen, Schleifenreferenzen für Orakel-Matrix, Gewichtsanteil und Rangfolge-Maß, und die Ansicht eines Kunden ohne Nachbarn (bei vielen falschen Kanten möglich)."""

from types import SimpleNamespace

import numpy as np
import pytest

import gat_algorithm as A
import gat_scenario as S
import gat_visualization as V


def _rand_graph(rng, n, p):
    M = np.triu((rng.random((n, n)) < p).astype(float), 1)
    return M + M.T


def _lk(z):
    return z if z > 0 else 0.2 * z


def _layer_loop(H, W, a_s, a_d, Ad):
    n = len(Ad)
    heads, f = a_s.shape
    Wh = H @ W
    out = np.zeros((n, heads * f))
    for h in range(heads):
        Wf = Wh[:, h * f:(h + 1) * f]
        for i in range(n):
            nb = [i] + [j for j in range(n) if Ad[i, j] > 0]
            e = np.array([_lk(a_s[h] @ Wf[i] + a_d[h] @ Wf[j]) for j in nb])
            al = np.exp(e - e.max())
            al /= al.sum()
            out[i, h * f:(h + 1) * f] = sum(al[q] * Wf[j] for q, j in enumerate(nb))
    return out


def _random_params(rng, d, heads, f, K):
    return {"W1": rng.normal(size=(d, heads * f)), "as1": rng.normal(size=(heads, f)), "ad1": rng.normal(size=(heads, f)),
            "W2": rng.normal(size=(heads * f, K)), "as2": rng.normal(size=(1, K)), "ad2": rng.normal(size=(1, K))}


def test_gat_forward_loss_and_all_gradients_match_independent_references_on_random_graphs():
    rng = np.random.default_rng(2)
    for _ in range(30):
        n = int(rng.integers(1, 9))
        Ad = _rand_graph(rng, n, rng.random())
        d, heads, f, K = int(rng.integers(1, 5)), int(rng.integers(1, 4)), int(rng.integers(1, 4)), int(rng.integers(2, 4))
        p = _random_params(rng, d, heads, f, K)
        X = rng.normal(size=(n, d))
        mask = A.edge_mask(Ad)
        ref = _layer_loop(np.maximum(_layer_loop(X, p["W1"], p["as1"], p["ad1"], Ad), 0), p["W2"], p["as2"], p["ad2"], Ad)
        logits = A.gat_forward(p, X, mask)[0]
        assert np.allclose(logits, ref)
        perm = rng.permutation(n)
        assert np.allclose(A.gat_forward(p, X[perm], A.edge_mask(Ad[np.ix_(perm, perm)]))[0], logits[perm])      # Äquivarianz
        y = rng.integers(0, K, size=n)
        tr = rng.random(n) < 0.6
        tr[0] = True
        wd = float(rng.choice([0.0, 5e-4, 0.05]))
        loss, gr = A.gat_loss_and_grads(p, X, y, tr, mask, wd)
        ce = np.mean([np.log(np.exp(ref[i] - ref[i].max()).sum()) + ref[i].max() - ref[i][y[i]] for i in np.flatnonzero(tr)])
        assert loss == pytest.approx(ce + 0.5 * wd * ((p["W1"] ** 2).sum() + (p["W2"] ** 2).sum()), abs=1e-7)
        for k in p:
            idx = tuple(rng.integers(0, s) for s in p[k].shape)
            pp = {a: b.copy() for a, b in p.items()}
            pm = {a: b.copy() for a, b in p.items()}
            pp[k][idx] += 1e-6
            pm[k][idx] -= 1e-6
            num = (A.gat_loss_and_grads(pp, X, y, tr, mask, wd)[0] - A.gat_loss_and_grads(pm, X, y, tr, mask, wd)[0]) / 2e-6
            assert gr[k][idx] == pytest.approx(num, rel=1e-4, abs=1e-5), k


def test_oracle_matrix_neighbor_mass_and_ranking_consistency_match_loops():
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(2, 9))
        Ad = _rand_graph(rng, n, 0.5)
        U = rng.random(n) < 0.5
        w = float(rng.choice([0.2, 0.5]))
        Ao = A.oracle_ahat(Ad, U, w)
        for i in range(n):
            row = np.zeros(n)
            row[i] = 1.0
            for j in np.flatnonzero(Ad[i]):
                row[j] = w if U[j] else 1.0
            assert np.allclose(Ao[i], row / row.sum())
        Wt = rng.random((n, n))
        shares = [sum(Wt[i, j] for j in np.flatnonzero(Ad[i]) if U[j]) / sum(Wt[i, j] for j in np.flatnonzero(Ad[i])) for i in range(n) if Ad[i].any()]
        if shares:
            assert A.neighbor_mass(Wt, Ad, U) == pytest.approx(float(np.mean(shares)))
        heads = 2
        al = [rng.random((n, n)) for _ in range(heads)]
        t = rng.random((n, heads))
        agree = total = 0
        for h in range(heads):
            for i in range(n):
                nb = np.flatnonzero(Ad[i])
                for a_ in range(len(nb)):
                    for b_ in range(a_ + 1, len(nb)):
                        j, k = nb[a_], nb[b_]
                        if t[j, h] == t[k, h] or abs(al[h][i, j] - al[h][i, k]) <= 1e-12:
                            continue
                        total += 1
                        agree += (al[h][i, j] > al[h][i, k]) == (t[j, h] > t[k, h])
        assert A.ranking_consistency(al, t, Ad) == pytest.approx(agree / total if total else 1.0)


def test_attention_view_of_a_customer_without_neighbors_does_not_crash():
    """Bei Anteil falscher Kanten 100 % und zwei Nachbarn je Kunde bleiben einzelne Kunden ohne Kante übrig; die Ansicht darf dann nicht abstürzen (max() über ein leeres Feld)."""
    g = S.generate(120, 3, 2, 1.0, 0.5, 6.0, 1.0, 7)
    iso = np.flatnonzero(g.A.sum(axis=1) == 0)
    assert len(iso) > 0
    a = SimpleNamespace(graph=g, gcn_weights=lambda: A.normalized_adjacency(g.A), mean_alpha=lambda: A.normalized_adjacency(g.A))
    fig = V.build_attention_view(a, int(iso[0]))
    assert len(fig.data) > 0
