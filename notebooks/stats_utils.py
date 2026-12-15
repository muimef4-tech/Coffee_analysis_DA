"""Общие функции для ноутбуков вопросов 2 и 3 (лежит рядом с ноутбуками)."""
import numpy as np
import pandas as pd
from scipy import stats


def welch_anova(df, group, value):
    """ANOVA Уэлча: сравнивает средние при разном разбросе. Возвращает F, p, omega^2-подобный размер."""
    g = [x[value].dropna().to_numpy() for _, x in df.groupby(group, observed=True)]
    g = [x for x in g if len(x) > 1]
    k = len(g)
    n = np.array([len(x) for x in g], float)
    m = np.array([x.mean() for x in g])
    v = np.array([x.var(ddof=1) for x in g])
    w = n / v
    mw = (w * m).sum() / w.sum()
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    lam = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k ** 2 - 1) * lam
    f = a / b
    df2 = (k ** 2 - 1) / (3 * lam)
    p = stats.f.sf(f, k - 1, df2)
    return f, p


def games_howell(df, group, value, alpha=0.05):
    """Попарные сравнения Games-Howell. diff = среднее(a) - среднее(b)."""
    s = df.groupby(group, observed=True)[value].agg(['count', 'mean', 'var'])
    k = len(s)
    rows = []
    names = list(s.index)
    for i in range(k):
        for j in range(i + 1, k):
            a, b = names[i], names[j]
            na, nb = s.loc[a, 'count'], s.loc[b, 'count']
            va, vb = s.loc[a, 'var'] / na, s.loc[b, 'var'] / nb
            diff = s.loc[a, 'mean'] - s.loc[b, 'mean']
            se = np.sqrt(0.5 * (va + vb))
            dof = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
            q = abs(diff) / se
            p = stats.studentized_range.sf(q, k, dof)
            qc = stats.studentized_range.ppf(1 - alpha, k, dof)
            rows.append({'a': a, 'b': b, 'diff': diff,
                         'ci_low': diff - qc * se, 'ci_high': diff + qc * se, 'p': p})
    return pd.DataFrame(rows)


def welch_diff(x, y):
    """Разность средних x - y: значение, 95% интервал, p-value (тест Уэлча)."""
    r = stats.ttest_ind(x, y, equal_var=False)
    ci = r.confidence_interval()
    return x.mean() - y.mean(), ci.low, ci.high, r.pvalue
