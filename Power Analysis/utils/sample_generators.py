"""
Sample data generators for the Power Analysis tutorial series.

All generators accept a seed parameter for reproducibility and return raw
observation arrays (not summary statistics), so that downstream code can
verify closed-form effect size formulas against values computed directly
from simulated data.
"""

import numpy as np
from typing import List, Sequence, Tuple


def simulate_independent_groups(
    n1: int,
    n2: int,
    mean1: float,
    mean2: float,
    sd1: float,
    sd2: float,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate two independent (between-subjects) groups of normal observations.

    Parameters
    ----------
    n1, n2 : int
        Sample size of group 1 and group 2.
    mean1, mean2 : float
        Population means of group 1 and group 2.
    sd1, sd2 : float
        Population standard deviations of group 1 and group 2.
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (group1, group2) observation arrays of length n1 and n2.
    """
    rng = np.random.default_rng(seed)
    group1 = rng.normal(mean1, sd1, n1)
    group2 = rng.normal(mean2, sd2, n2)
    return group1, group2


def simulate_paired_samples(
    n_subjects: int,
    mean1: float,
    mean2: float,
    sd1: float,
    sd2: float,
    r: float,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate paired (within-subjects) observations with a specified
    correlation between the two repeated measurements.

    Draws from a bivariate normal distribution with the requested marginal
    means and standard deviations and the requested Pearson correlation r,
    i.e. covariance = r * sd1 * sd2. This is the standard approach for
    generating correlated repeated-measures data with known ground-truth
    parameters (e.g. for verifying the d_z / d_rm / SD_diff formulas of
    Lakens, 2013, against empirically simulated data).

    Parameters
    ----------
    n_subjects : int
        Number of subjects (pairs).
    mean1, mean2 : float
        Population means of measurement 1 and measurement 2.
    sd1, sd2 : float
        Population standard deviations of measurement 1 and measurement 2.
    r : float
        Population Pearson correlation between the two measurements.
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (measurement1, measurement2) arrays, each of length n_subjects, with
        row i of each array belonging to the same subject.
    """
    rng = np.random.default_rng(seed)
    mean_vec = [mean1, mean2]
    cov_matrix = [
        [sd1**2, r * sd1 * sd2],
        [r * sd1 * sd2, sd2**2]
    ]
    samples = rng.multivariate_normal(mean_vec, cov_matrix, size=n_subjects)
    return samples[:, 0], samples[:, 1]


def simulate_one_way_between(
    ns: Sequence[int],
    means: Sequence[float],
    sds: Sequence[float],
    seed: int = 42
) -> List[np.ndarray]:
    """Simulate k independent (between-subjects) groups of normal
    observations, for one-way ANOVA designs with more than two groups.

    Generalization of `simulate_independent_groups` to k >= 2 groups. This
    is the k-group case where Cohen's f (rather than Cohen's d) becomes the
    natural effect size, since d only compares two means at a time.

    Parameters
    ----------
    ns : Sequence[int]
        Sample size of each group, length k.
    means : Sequence[float]
        Population mean of each group, length k.
    sds : Sequence[float]
        Population standard deviation of each group, length k.
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    List[np.ndarray]
        One observation array per group, in the order given.
    """
    rng = np.random.default_rng(seed)
    return [rng.normal(mean, sd, n) for n, mean, sd in zip(ns, means, sds)]


def simulate_one_way_within(
    n_subjects: int,
    means: Sequence[float],
    sds: Sequence[float],
    r: float,
    seed: int = 42
) -> List[np.ndarray]:
    """Simulate k repeated (within-subjects) measurements per subject, under
    compound symmetry (a single common pairwise correlation r between every
    pair of the k measurements).

    Generalization of `simulate_paired_samples` to k >= 2 repeated measures.
    Compound symmetry (and therefore perfect sphericity) is assumed by
    construction; simulating sphericity *violations* (heterogeneous pairwise
    correlations) is deliberately out of scope here and left for a later
    notebook that specifically addresses sphericity.

    Parameters
    ----------
    n_subjects : int
        Number of subjects.
    means : Sequence[float]
        Population mean of each of the k repeated measurements.
    sds : Sequence[float]
        Population standard deviation of each of the k repeated
        measurements.
    r : float
        Common Pearson correlation between every pair of repeated
        measurements (compound symmetry).
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    List[np.ndarray]
        One array per repeated measurement, each of length n_subjects, with
        row i of every array belonging to the same subject.
    """
    rng = np.random.default_rng(seed)
    k = len(means)
    sds_arr = np.asarray(sds)
    cov_matrix = np.outer(sds_arr, sds_arr) * r
    np.fill_diagonal(cov_matrix, sds_arr**2)
    samples = rng.multivariate_normal(means, cov_matrix, size=n_subjects)
    return [samples[:, i] for i in range(k)]


def simulate_within_subjects_general(
    n_subjects: int,
    means: Sequence[float],
    sds: Sequence[float],
    corr_matrix: np.ndarray,
    seed: int = 42
) -> List[np.ndarray]:
    """Simulate k repeated (within-subjects) measurements per subject, given
    an arbitrary pairwise correlation matrix (not assumed compound-symmetric).

    Generalization of `simulate_one_way_within` (compound symmetry: one
    common r for every pair) to designs where sphericity is violated by
    construction -- pairwise correlations differ across pairs of repeated
    measurements -- or where a full correlation matrix is needed because
    the design has more than one within-subject factor (e.g. a 2x2
    within-subjects design has 6 pairwise correlations among its 4 cells,
    not one).

    Parameters
    ----------
    n_subjects : int
        Number of subjects.
    means : Sequence[float]
        Population mean of each of the k repeated measurements/cells.
    sds : Sequence[float]
        Population standard deviation of each of the k repeated
        measurements/cells.
    corr_matrix : np.ndarray
        k x k matrix of pairwise Pearson correlations (symmetric, unit
        diagonal) among the k repeated measurements/cells.
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    List[np.ndarray]
        One array per repeated measurement/cell, each of length n_subjects,
        with row i of every array belonging to the same subject.
    """
    rng = np.random.default_rng(seed)
    k = len(means)
    sds_arr = np.asarray(sds)
    corr_matrix = np.asarray(corr_matrix)
    cov_matrix = np.outer(sds_arr, sds_arr) * corr_matrix
    np.fill_diagonal(cov_matrix, sds_arr**2)
    samples = rng.multivariate_normal(means, cov_matrix, size=n_subjects)
    return [samples[:, i] for i in range(k)]
