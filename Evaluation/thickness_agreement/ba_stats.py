"""Bland-Altman limits of agreement for multiple observations per individual
(Bland & Altman 2007, J Biopharm Stat 17:571-582, case where the true value varies: here both eyes of a participant)."""
import numpy as np
import pandas as pd


def ba_rm(d, subj):
    """d: differences (one per eye), subj: participant id per eye.
    Returns bias, SD of the differences (between + within participant), ICC of the differences, LoA (lower, upper)."""
    d = np.asarray(d, float)
    g = pd.Series(d).groupby(np.asarray(subj)); m = g.size().values; n = len(d); k = len(m)
    means = g.mean().values; grand = d.mean()
    msb = (m * (means - grand) ** 2).sum() / (k - 1)
    msw = ((d - g.transform('mean').values) ** 2).sum() / (n - k)
    div = (n ** 2 - (m ** 2).sum()) / ((k - 1) * n)
    s2b = max((msb - msw) / div, 0.0)
    sd = np.sqrt(s2b + msw)
    return grand, sd, s2b / (s2b + msw), (grand - 1.96 * sd, grand + 1.96 * sd)
