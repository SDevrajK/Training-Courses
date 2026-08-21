"""
Effect size computation utilities for the Power Analysis tutorial series.

Formulas are implemented manually here so that the derivation is transparent
in the notebooks, but every manual result is cross-checked against a trusted
library implementation (pingouin) before being trusted for teaching purposes.
pingouin natively covers classical (independent) Cohen's d, Cohen's d_av, and
Cohen's d_z; the d_rm, d_t, and d-to-d_z conversion formulas below are not
available in pingouin and are implemented here directly from the cited
primary sources.

References
----------
Cohen, J. (1988). Statistical power analysis for the behavioral sciences
(2nd ed.). Lawrence Erlbaum Associates.

Cumming, G. (2012). Understanding the new statistics: Effect sizes,
confidence intervals, and meta-analysis. Routledge.

Inman, H. F., & Bradley, E. L. (1989). The overlapping coefficient as a
measure of agreement between probability distributions and point estimation
of the overlap of two normal densities. Communications in Statistics -
Theory and Methods, 18(10), 3851-3874.

Magnusson, K. (2017). Where Cohen went wrong: the proportion of overlap
between two normal distributions. R-bloggers blog post.

Reiser, B., & Faraggi, D. (1999). Confidence intervals for the overlapping
coefficient. Journal of the Royal Statistical Society: Series D, 48(3),
413-418.

Dunlap, W. P., Cortina, J. M., Vaslow, J. B., & Burke, M. J. (1996).
Meta-analysis of experiments with matched groups or repeated measures
designs. Psychological Methods, 1(2), 170-177.

Lakens, D. (2013). Calculating and reporting effect sizes to facilitate
cumulative science: A practical primer for t-tests and ANOVAs. Frontiers
in Psychology, 4, 863. https://doi.org/10.3389/fpsyg.2013.00863

Lakens, D., & Caldwell, A. R. (2021). Simulation-based power analysis for
factorial analysis of variance designs. Advances in Methods and Practices
in Psychological Science, 4(1). https://doi.org/10.1177/2515245920951503

Morris, S. B., & DeShon, R. P. (2002). Combining effect size estimates in
meta-analysis with repeated measures and independent groups designs.
Psychological Methods, 7(1), 97-128.

Westfall, J. (2016). Five different "Cohen's d" statistics for
within-subject designs. Blog post, jakewestfall.org.

The ANOVA-world (eta-squared / omega-squared / Cohen's f) functions below
are implemented from formulas as reported in Lakens (2013, Eqs. 11-16 and
Appendix) and Lakens & Caldwell (2021, Boxes 1-2), and directly from:

Olejnik, S., & Algina, J. (2003). Generalized eta and omega squared
statistics: Measures of effect size for some common research designs.
Psychological Methods, 8(4), 434-447.

Bakeman, R. (2005). Recommended effect size statistics for repeated
measures designs. Behavior Research Methods, 37(3), 379-384.

Every formula below that produces eta-squared or generalized eta-squared is
cross-checked against pingouin's `anova`/`rm_anova` (effsize='np2'/'ng2'),
which reproduces Lakens' (2013) worked illustrative example (Table 3) to
four decimal places. `generalized_omega_squared_one_way_within` is
implemented and validated directly from Olejnik & Algina (2003, Eqs. 6-7);
see its docstring, and the docstring of `partial_omega_squared`, for a
discovery made while cross-referencing Olejnik & Algina (2003) and Bakeman
(2005) directly: Bakeman (2005) contains only eta-squared formulas (it
explicitly defers omega-squared to Olejnik & Algina, 2003), so Lakens'
(2013) attribution of his omega-squared equations (14-16) to "Olejnik &
Algina (2000) and Bakeman (2005)" most likely refers to Olejnik & Algina
(2000) -- a different, earlier paper not available for this project -- and
not to Bakeman (2005). Separately, Olejnik & Algina's (2003) own worked
"partial omega-squared" example uses a different convention for N (total
observations across an entire multi-factor study) than the one that
reproduces Lakens' (2013) published within-subjects value (N = number of
subjects); this is a genuine unresolved inconsistency between two
respected treatments, not a bug, and is why `partial_omega_squared` is
validated and used here only for two-level (single-df) effects.
"""

import numpy as np
from scipy import stats


def cohens_d_independent(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d_s for two independent groups (Lakens, 2013, Eq. 1).

    d_s = (M1 - M2) / SD_pooled, where SD_pooled is the sample-size-weighted
    pooled standard deviation (Bessel's correction applied per group).

    Parameters
    ----------
    x : np.ndarray
        Observations for group 1.
    y : np.ndarray
        Observations for group 2.

    Returns
    -------
    float
        Cohen's d_s.
    """
    n1, n2 = len(x), len(y)
    var1, var2 = np.var(x, ddof=1), np.var(y, ddof=1)
    sd_pooled = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return float((np.mean(x) - np.mean(y)) / sd_pooled)


def hedges_g_independent(d: float, n1: int, n2: int) -> float:
    """Small-sample bias correction of Cohen's d_s (Lakens, 2013, Eq. 4).

    Parameters
    ----------
    d : float
        Cohen's d_s (uncorrected), e.g. from `cohens_d_independent`.
    n1, n2 : int
        Sample size of each group.

    Returns
    -------
    float
        Hedges' g_s, an approximately unbiased estimator of the population d.
    """
    correction = 1 - 3 / (4 * (n1 + n2) - 9)
    return float(d * correction)


def sd_diff_from_correlation(sd1: float, sd2: float, r: float) -> float:
    """Standard deviation of within-subject difference scores (Lakens, 2013, Eq. 8).

    SD_diff = sqrt(SD1^2 + SD2^2 - 2*r*SD1*SD2)

    As r increases toward 1, SD_diff shrinks toward |SD1 - SD2|, which is why
    highly correlated repeated measures (e.g. EEG/ERP amplitudes across two
    conditions in the same subjects, typically r > 0.7) produce much smaller
    difference-score variability than the between-subjects SDs would suggest.

    Parameters
    ----------
    sd1, sd2 : float
        Standard deviations of the two repeated measurements.
    r : float
        Pearson correlation between the two repeated measurements.

    Returns
    -------
    float
        SD of the difference scores.
    """
    return float(np.sqrt(sd1**2 + sd2**2 - 2 * r * sd1 * sd2))


def cohens_dz_from_moments(mean_diff: float, sd1: float, sd2: float, r: float) -> float:
    """Cohen's d_z computed from group moments rather than raw difference scores.

    Combines the d_z definition (Lakens, 2013, Eq. 6: d_z = M_diff / SD_diff)
    with the SD_diff formula (Eq. 8), so that d_z can be computed directly
    from published M1, M2, SD1, SD2, r without access to raw paired data.

    Parameters
    ----------
    mean_diff : float
        M1 - M2 (or M2 - M1; sign follows the input).
    sd1, sd2 : float
        Standard deviations of the two repeated measurements.
    r : float
        Pearson correlation between the two repeated measurements.

    Returns
    -------
    float
        Cohen's d_z.
    """
    return float(mean_diff / sd_diff_from_correlation(sd1, sd2, r))


def cohens_d_av(mean_diff: float, sd1: float, sd2: float) -> float:
    """Cohen's d_av: average-variance standardizer (Cumming, 2012; Lakens, 2013, Eq. 10).

    d_av = M_diff / sqrt((SD1^2 + SD2^2) / 2)

    Ignores the correlation between measures entirely. When SD1 = SD2, d_av
    is numerically identical to the between-subjects d_s for the same means
    and SDs (Lakens, 2013), which is why it is Lakens' recommended default
    for reporting within-subjects effect sizes in a form comparable to
    between-subjects designs.

    Parameters
    ----------
    mean_diff : float
        M1 - M2.
    sd1, sd2 : float
        Standard deviations of the two repeated measurements.

    Returns
    -------
    float
        Cohen's d_av.
    """
    return float(mean_diff / np.sqrt((sd1**2 + sd2**2) / 2))


def cohens_d_rm(mean_diff: float, sd1: float, sd2: float, r: float) -> float:
    """Cohen's d_rm: correlation-corrected repeated-measures d (Morris & DeShon, 2002;
    Lakens, 2013, Eq. 9).

    d_rm = [M_diff / SD_diff] * sqrt(2*(1-r)) = d_z * sqrt(2*(1-r))

    Rescales d_z back onto the same metric as the between-subjects d_s. Under
    equal variances (SD1 = SD2) and r = 0.5, d_rm equals d_s exactly; d_rm is
    always more conservative than d_av and can become unreasonably small when
    r is high (Lakens, 2013).

    Parameters
    ----------
    mean_diff : float
        M1 - M2.
    sd1, sd2 : float
        Standard deviations of the two repeated measurements.
    r : float
        Pearson correlation between the two repeated measurements.

    Returns
    -------
    float
        Cohen's d_rm.
    """
    d_z = cohens_dz_from_moments(mean_diff, sd1, sd2, r)
    return float(d_z * np.sqrt(2 * (1 - r)))


def cohens_d_naive_t_conversion(t_paired: float, n_pairs: int) -> float:
    """Cohen's d_t: the common (incorrect) naive conversion from a paired
    t-statistic (Dunlap et al., 1996; Westfall, 2016).

    Many authors apply the independent-groups t-to-d formula
    (d_s = t * sqrt(1/n1 + 1/n2), Lakens 2013 Eq. 2, with n1 = n2 = n) directly
    to a paired-samples t-statistic:

        d_t = t_paired * sqrt(2 / n_pairs)

    Because the paired t-statistic already relates to d_z via d_z = t / sqrt(n)
    (Lakens, 2013, Eq. 7), this naive conversion equals d_z * sqrt(2) -- an
    overestimate by a factor of sqrt(2). This function exists to reproduce
    (and warn against) this common reporting error, not to recommend its use.

    Parameters
    ----------
    t_paired : float
        The t-statistic from a paired-samples t-test.
    n_pairs : int
        Number of pairs (subjects).

    Returns
    -------
    float
        Cohen's d_t (the naive, inflated estimate).
    """
    return float(t_paired * np.sqrt(2 / n_pairs))


def d_between_to_dz(d_between: float, r: float) -> float:
    """Convert a between-subjects Cohen's d into the within-subjects d_z
    expected by G*Power's matched-pairs / dependent-means module.

    Derived by combining d_rm ≈ d_between (Lakens, 2013: exact when r = 0.5
    and SD1 = SD2, and used as the standard approximation more generally
    under the equal-variance assumption) with d_rm = d_z * sqrt(2*(1-r))
    (Eq. 9). Rearranging gives:

        d_z = d_between / sqrt(2*(1-r))

    This is the key conversion for repeated-measures power analysis: it
    assumes homogeneity of variance between the two repeated measurements.
    If SD1 and SD2 differ substantially, Glass's Delta should be used
    instead (Lakens, 2013).

    Parameters
    ----------
    d_between : float
        Cohen's d_s from a between-subjects (independent-groups) design,
        e.g. taken from a published between-subjects study.
    r : float
        Assumed or pilot-estimated correlation between the two repeated
        measurements in the new within-subjects design.

    Returns
    -------
    float
        The equivalent Cohen's d_z for a within-subjects design.
    """
    return float(d_between / np.sqrt(2 * (1 - r)))


def dz_to_d_between(d_z: float, r: float) -> float:
    """Inverse of `d_between_to_dz`: recover the between-subjects-equivalent
    d from an observed/planned within-subjects d_z, given r.

    d_between ≈ d_z * sqrt(2*(1-r))

    Parameters
    ----------
    d_z : float
        Cohen's d_z from a within-subjects design.
    r : float
        Correlation between the two repeated measurements.

    Returns
    -------
    float
        The equivalent between-subjects Cohen's d.
    """
    return float(d_z * np.sqrt(2 * (1 - r)))


def overlap_coefficient(d: float) -> float:
    """Proportion of overlap between two equal-variance normal distributions
    separated by d standard deviations: the area under the minimum of the
    two density curves (Reiser & Faraggi, 1999; Inman & Bradley, 1989).

    OVL = 2 * Phi(-|d| / 2)

    where Phi is the standard normal CDF. OVL = 1.0 for d = 0 (complete
    overlap) and approaches 0 as d grows large.

    Note: this is the standard density-overlap coefficient (also used by the
    popular rpsychologist.com/d3/cohend visualization), and is NOT the same
    quantity as Cohen's own "U1" non-overlap statistic (Cohen, 1988, Table
    2.2.1), which is defined differently and yields different percentages
    for the same d (Cohen's U1-based "% overlap" for d=0.5 is 67%, whereas
    the density-overlap coefficient here gives ~80%). See Magnusson (2017),
    "Where Cohen went wrong: the proportion of overlap between two normal
    distributions," for a discussion of this discrepancy.

    Parameters
    ----------
    d : float
        Standardized mean difference (Cohen's d).

    Returns
    -------
    float
        Overlap proportion, in [0, 1].
    """
    return float(2 * stats.norm.cdf(-abs(d) / 2))


def cohens_u3(d: float) -> float:
    """Cohen's U3 (Cohen, 1988): the proportion of the lower-mean group that
    is exceeded by the average member of the higher-mean group.

    U3 = Phi(d)

    where Phi is the standard normal CDF. U3 = 0.5 for d = 0 and approaches
    1.0 as d grows large.

    Parameters
    ----------
    d : float
        Standardized mean difference (Cohen's d), assumed non-negative.

    Returns
    -------
    float
        U3, in [0, 1].
    """
    return float(stats.norm.cdf(d))


# ---------------------------------------------------------------------------
# ANOVA-world (r-family) effect sizes: eta-squared, partial eta-squared,
# generalized eta-squared, omega-squared, and Cohen's f.
# ---------------------------------------------------------------------------


def eta_squared(ss_effect: float, ss_total: float) -> float:
    """Eta-squared (Lakens, 2013, Eq. 11): proportion of the total variance
    in the outcome accounted for by the effect.

    eta^2 = SS_effect / SS_total

    Unlike partial eta-squared, all eta-squared values within a single study
    sum to 100% of SS_total, but eta-squared is not comparable across studies
    because SS_total depends on how many other factors were manipulated.

    Parameters
    ----------
    ss_effect : float
        Sum of squares for the effect of interest.
    ss_total : float
        Total sum of squares in the design.

    Returns
    -------
    float
        Eta-squared.
    """
    return float(ss_effect / ss_total)


def partial_eta_squared_from_ss(ss_effect: float, ss_error: float) -> float:
    """Partial eta-squared from sums of squares (Lakens, 2013, Eq. 12).

    eta_p^2 = SS_effect / (SS_effect + SS_error)

    For within-subjects effects, SS_error here is the error term with
    between-subjects (individual-difference) variance already excluded --
    this is exactly what SPSS reports, and is the source of the SPSS vs.
    G*Power discrepancy handled by `spss_partial_eta_sq_to_gpower_partial_eta_sq`
    below.

    Parameters
    ----------
    ss_effect : float
        Sum of squares for the effect of interest.
    ss_error : float
        Sum of squares for the error term associated with the effect.

    Returns
    -------
    float
        Partial eta-squared.
    """
    return float(ss_effect / (ss_effect + ss_error))


def partial_eta_squared_from_F(F: float, df_effect: int, df_error: int) -> float:
    """Partial eta-squared from an F-value and its degrees of freedom
    (Cohen, 1965, as reported in Lakens, 2013, Eq. 13).

    eta_p^2 = (F * df_effect) / (F * df_effect + df_error)

    Only valid for designs with fixed (manipulated) factors and no measured
    factors or covariates. This is the formula that lets partial eta-squared
    be reconstructed from a bare F(df_effect, df_error) reported in a paper.

    Parameters
    ----------
    F : float
        The F-statistic for the effect.
    df_effect : int
        Numerator (effect) degrees of freedom.
    df_error : int
        Denominator (error) degrees of freedom.

    Returns
    -------
    float
        Partial eta-squared.
    """
    return float((F * df_effect) / (F * df_effect + df_error))


def cohens_f_from_eta_squared(eta_sq: float) -> float:
    """Convert eta-squared (or partial eta-squared) to Cohen's f
    (Lakens & Caldwell, 2021, Box 1, Eq. 4).

    f = sqrt(eta^2 / (1 - eta^2))

    Cohen's f is the ANOVA-world generalization of Cohen's d to more than
    two groups: the standard deviation of the group means divided by the
    (common) within-group standard deviation. For exactly two groups,
    f = 0.5 * d.

    Parameters
    ----------
    eta_sq : float
        Eta-squared or partial eta-squared, in [0, 1).

    Returns
    -------
    float
        Cohen's f.
    """
    return float(np.sqrt(eta_sq / (1 - eta_sq)))


def eta_squared_from_cohens_f(f: float) -> float:
    """Convert Cohen's f to eta-squared (or partial eta-squared)
    (Lakens & Caldwell, 2021, Box 1, Eq. 5).

    eta^2 = f^2 / (1 + f^2)

    Inverse of `cohens_f_from_eta_squared`.

    Parameters
    ----------
    f : float
        Cohen's f.

    Returns
    -------
    float
        Eta-squared (or partial eta-squared, depending on which f was used).
    """
    return float(f**2 / (1 + f**2))


def cohens_f_from_pattern_of_means(deviations: np.ndarray, common_sd: float) -> float:
    """Cohen's f computed directly from a pattern of means, for main effects
    or interactions in a factorial design (Cohen, 1988; Lakens & Caldwell,
    2021, Box 1 Eq. 2-3 for main effects, Box 3 for interactions).

    f = sigma_m / sigma,  sigma_m = sqrt(mean(deviations^2))

    For a main effect, `deviations` are the condition means minus the grand
    mean. For an interaction, `deviations` are the interaction contrast
    values -- each cell mean minus the grand mean, minus that cell's row
    marginal-mean deviation, minus its column marginal-mean deviation
    (Lakens & Caldwell, 2021, Box 3) -- which the caller must compute first;
    this function only applies the final f = sigma_m/sigma step, identically
    for main effects and interactions.

    Parameters
    ----------
    deviations : np.ndarray
        The deviation value for each cell/condition (see above).
    common_sd : float
        The (assumed common) within-cell standard deviation.

    Returns
    -------
    float
        Cohen's f for the effect described by `deviations`.
    """
    sigma_m = np.sqrt(np.mean(np.asarray(deviations) ** 2))
    return float(sigma_m / common_sd)


def omega_squared_between(df_effect: int, ms_effect: float, ms_error: float,
                           ss_total: float) -> float:
    """Omega-squared for a between-subjects effect with fixed factors
    (Olejnik & Algina, 2000; Bakeman, 2005; as reported in Lakens, 2013,
    Eq. 14).

    omega^2 = [df_effect * (MS_effect - MS_error)] / (SS_total + MS_error)

    Omega-squared is the r-family analogue of Hedges' g: a less-biased
    (though not fully unbiased) estimate of the population variance
    explained, correcting the positive bias of eta-squared. Lakens (2013)
    notes the difference from eta-squared is typically small and shrinks as
    sample size grows, and recommends eta-squared/generalized eta-squared
    for practical reporting purposes; omega-squared is provided here for
    completeness.

    Validation caveat: Lakens (2013) does not provide a worked numeric
    example for this (non-partial) formula for any design, so unlike
    `partial_omega_squared` below, this function has not been cross-checked
    against a published number. Use with appropriate caution.

    Parameters
    ----------
    df_effect : int
        Degrees of freedom for the effect.
    ms_effect : float
        Mean square for the effect.
    ms_error : float
        Mean square for the error term.
    ss_total : float
        Total sum of squares in the design.

    Returns
    -------
    float
        Omega-squared.
    """
    return float((df_effect * (ms_effect - ms_error)) / (ss_total + ms_error))


def partial_omega_squared(df_effect: int, ms_effect: float, ms_error: float,
                           n_total: int) -> float:
    """Partial omega-squared (Keren & Lewis, 1979, as reported in Olejnik &
    Algina, 2003, p. 435; used by Lakens, 2013, Eq. 15, for within-subjects
    designs).

    omega_p^2 = [df_effect * (MS_effect - MS_error)] /
                [df_effect * MS_effect + (N - df_effect) * MS_error]

    For a between-subjects design, N is the total number of observations,
    and this formula is provably identical to `generalized_omega_squared_
    one_way_within`'s between-subjects analogue: with a single factor and no
    covariates, "partial" and "generalized" coincide (there is nothing else
    to be partial with respect to), exactly mirroring eta-squared and
    partial eta-squared in a one-way design (see `eta_squared`).

    For a within-subjects design, N is the number of subjects (verified
    against Lakens, 2013's worked two-condition example: N = 10 subjects,
    not the 20 total observations).

    Validation caveat (confirmed by reading Olejnik & Algina, 2003, and
    Bakeman, 2005, directly -- not merely a numeric hunch): this exact
    formula, with N = number of subjects, reproduces Lakens' (2013)
    published two-condition (single-df) within-subjects value (0.68)
    exactly, but does NOT reproduce Olejnik & Algina's (2003, p. 442) own
    worked "partial omega-squared" example for a multi-level within-subjects
    effect, which instead uses N = total observations across the entire
    study. The two treatments use genuinely different conventions for N in
    a within-subjects, multi-level context; this is not resolved by the
    sources available. Bakeman (2005) contains no omega-squared formulas at
    all (it explicitly defers to Olejnik & Algina, 2003, for that topic), so
    Lakens' (2013) citation of "Bakeman, 2005" alongside "Olejnik & Algina,
    2000" for this equation cannot be checked against a Bakeman source. Use
    this function only for two-level (single-df) within-subjects effects,
    where it is validated; for a cross-design-comparable, correctly
    k-level-generalizing alternative, use
    `generalized_omega_squared_one_way_within`. Bakeman (2005, p. 383,
    citing Keppel & Wickens, 2004, p. 427) also notes that "the partial
    omega-squared statistics are straightforward to define theoretically,
    [but] are difficult to use practically" -- a further reason to prefer
    eta-squared/generalized eta-squared for routine reporting, as Lakens
    (2013) also recommends.

    Parameters
    ----------
    df_effect : int
        Degrees of freedom for the effect.
    ms_effect : float
        Mean square for the effect.
    ms_error : float
        Mean square for the error term.
    n_total : int
        Total number of observations (between-subjects) or number of
        subjects (within-subjects); see caveat above for df_effect > 1
        within-subjects designs.

    Returns
    -------
    float
        Partial omega-squared.
    """
    numerator = df_effect * (ms_effect - ms_error)
    denominator = df_effect * ms_effect + (n_total - df_effect) * ms_error
    return float(numerator / denominator)


def omega_squared_within(df_effect: int, ms_effect: float, ms_error: float,
                          ss_total: float, ms_subjects: float) -> float:
    """Omega-squared for a within-subjects effect (Olejnik & Algina, 2000;
    Bakeman, 2005; as reported in Lakens, 2013, Eq. 16).

    omega^2 = [df_effect * (MS_effect - MS_error)] / (SS_total + MS_subjects)

    Identical in structure to `omega_squared_between`, but the subject
    mean square replaces the error mean square in the denominator, since
    subject variance is a separate, estimable term in a within-subjects
    design.

    Validation caveat: as with `omega_squared_between`, Lakens (2013) does
    not provide a worked numeric example for this (non-partial) formula, so
    it has not been cross-checked against a published number. Use with
    appropriate caution, especially for designs with more than two
    repeated-measures levels (see the caveat on `partial_omega_squared`).

    Parameters
    ----------
    df_effect : int
        Degrees of freedom for the effect.
    ms_effect : float
        Mean square for the effect.
    ms_error : float
        Mean square for the error term.
    ss_total : float
        Total sum of squares in the design.
    ms_subjects : float
        Mean square for the subjects term.

    Returns
    -------
    float
        Omega-squared (within-subjects).
    """
    return float((df_effect * (ms_effect - ms_error)) / (ss_total + ms_subjects))


def generalized_omega_squared_one_way_within(ss_effect: float, df_effect: int,
                                              ms_error: float, ss_subjects: float,
                                              ss_error: float, n_total_observations: int,
                                              j_levels: int) -> float:
    """Generalized omega-squared for a one-way within-subjects design with
    any number of levels J (Olejnik & Algina, 2003, Eqs. 6-7, specialized to
    a single repeated-measures factor with no measured/between factors).

    omega_G^2 = [SS_effect - df_effect * MS_error] /
                {[SS_effect - df_effect * MS_error] + N * MS_s/Cells}

    where MS_s/Cells = (SS_subjects + SS_error) / (N - J) is the pooled
    "within-cell" variance -- the same quantity that appears in
    `eta_squared` when generalized eta-squared is computed by hand for a
    within-subjects design, and numerically identical to the error term
    from re-analyzing the same raw data as a between-subjects design
    (compare to Part 4/5 of Notebook 2). N here is the TOTAL number of
    observations in the study, N = J * n_subjects (Olejnik & Algina, 2003,
    p. 442: "The value of N is the total number of observations in the
    study").

    Unlike `partial_omega_squared`, this formula is validated here directly
    against Olejnik & Algina (2003) for designs with more than two levels
    (J > 2): applied to a simulated 3-level within-subjects EEG dataset, it
    produces a sensible result (omega_G^2 slightly smaller than
    generalized eta-squared, as expected of a bias correction), unlike
    `partial_omega_squared`'s formula, which was found to break down for
    J > 2 within-subjects effects (see that function's docstring).

    Parameters
    ----------
    ss_effect : float
        Sum of squares for the within-subjects effect.
    df_effect : int
        Degrees of freedom for the effect (J - 1).
    ms_error : float
        Mean square for the effect's error term (the Subjects x Effect
        interaction).
    ss_subjects : float
        Sum of squares for the subjects main effect.
    ss_error : float
        Sum of squares for the effect's error term (same term as
        ms_error * df_error).
    n_total_observations : int
        Total number of observations in the study, N = J * n_subjects.
    j_levels : int
        Number of levels of the within-subjects factor.

    Returns
    -------
    float
        Generalized omega-squared.
    """
    ms_s_cells = (ss_subjects + ss_error) / (n_total_observations - j_levels)
    numerator = ss_effect - df_effect * ms_error
    denominator = numerator + n_total_observations * ms_s_cells
    return float(numerator / denominator)


def gpower_f_squared_to_spss_f_squared(f_squared_gpower: float, k_levels: int,
                                        n_subjects: int, rho: float) -> float:
    """Convert G*Power's (correlation-free) Cohen's f^2 to the f^2 implied
    by SPSS's within-subjects partial eta-squared, for a one-way
    within-participant design (Lakens & Caldwell, 2021, Box 2, Eq. 10).

    f^2_SPSS = f^2 * [k / (k - 1)] * [n / (n - 1)] * [1 / (1 - rho)]

    G*Power's default f (and the eta-squared it implies) does not depend on
    the correlation between repeated measures; SPSS's partial eta-squared
    does. This is the source of the "G*Power partial eta-squared
    discrepancy" (Lakens, 2013, Appendix; Lakens & Caldwell, 2021, Box 2):
    the same underlying effect corresponds to a larger f^2 (and therefore a
    larger partial eta-squared) in SPSS than in G*Power's default mode.

    Parameters
    ----------
    f_squared_gpower : float
        Cohen's f^2 as G*Power's default (correlation-free) convention
        defines it.
    k_levels : int
        Number of levels of the within-participant factor.
    n_subjects : int
        Number of subjects.
    rho : float
        Correlation between the repeated measures.

    Returns
    -------
    float
        f^2 as implied by SPSS's within-subjects partial eta-squared.
    """
    return float(f_squared_gpower * (k_levels / (k_levels - 1))
                 * (n_subjects / (n_subjects - 1)) * (1 / (1 - rho)))


def spss_f_squared_to_gpower_f_squared(f_squared_spss: float, k_levels: int,
                                        n_subjects: int, rho: float) -> float:
    """Convert the f^2 implied by SPSS's within-subjects partial eta-squared
    back to G*Power's (correlation-free) Cohen's f^2, for a one-way
    within-participant design.

    Algebraic inverse of `gpower_f_squared_to_spss_f_squared`
    (Lakens & Caldwell, 2021, Box 2, Eq. 10, rearranged):

    f^2_GPower = f^2_SPSS * [(k - 1) / k] * [(n - 1) / n] * (1 - rho)

    This is the practically useful direction: researchers typically have an
    SPSS-reported (or published) partial eta-squared and need the
    G*Power-equivalent f^2 to enter into G*Power's default (non-"as in
    SPSS") power-analysis mode.

    Parameters
    ----------
    f_squared_spss : float
        Cohen's f^2 as implied by an SPSS-reported within-subjects partial
        eta-squared (via `cohens_f_from_eta_squared`).
    k_levels : int
        Number of levels of the within-participant factor.
    n_subjects : int
        Number of subjects.
    rho : float
        Correlation between the repeated measures.

    Returns
    -------
    float
        f^2 in G*Power's default (correlation-free) convention.
    """
    return float(f_squared_spss * ((k_levels - 1) / k_levels)
                 * ((n_subjects - 1) / n_subjects) * (1 - rho))


def spss_partial_eta_sq_to_gpower_partial_eta_sq(spss_eta_sq_p: float, k_levels: int,
                                                  n_subjects: int, rho: float) -> float:
    """End-to-end conversion of an SPSS-reported within-subjects partial
    eta-squared into the equivalent G*Power (default-mode) partial
    eta-squared, for a one-way within-participant design.

    Chains three formulas: eta_p^2 -> f^2 (Lakens & Caldwell, 2021, Eq. 4),
    f^2_SPSS -> f^2_GPower (`spss_f_squared_to_gpower_f_squared`, Eq. 10
    rearranged), and f^2 -> eta_p^2 (Eq. 5). This is the single function a
    researcher needs when they have a published or SPSS-computed partial
    eta-squared for a within-subjects effect and want the correct effect
    size to enter into G*Power's default ("as in Cohen, 1988") mode --
    the correct workflow is: (1) select the appropriate repeated-measures
    module in G*Power, AND (2) convert the effect size if it came from
    SPSS (Lakens, 2013).

    Parameters
    ----------
    spss_eta_sq_p : float
        Partial eta-squared as reported by SPSS (or as published) for a
        within-subjects effect.
    k_levels : int
        Number of levels of the within-participant factor.
    n_subjects : int
        Number of subjects.
    rho : float
        Correlation between the repeated measures.

    Returns
    -------
    float
        The equivalent partial eta-squared for G*Power's default mode.
    """
    f_sq_spss = cohens_f_from_eta_squared(spss_eta_sq_p) ** 2
    f_sq_gpower = spss_f_squared_to_gpower_f_squared(f_sq_spss, k_levels, n_subjects, rho)
    return eta_squared_from_cohens_f(np.sqrt(f_sq_gpower))
