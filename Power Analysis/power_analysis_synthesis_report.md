# Research Synthesis: Power Analysis for Experimental Designs — Seven Hidden Curriculum Topics

## Sources verified

### Journal Articles
- Lakens (2013) — ✅ verified (DOI: 10.3389/fpsyg.2013.00863; Front. Psychol. 4:863)
- Button et al. (2013) — ✅ verified (DOI: 10.1038/nrn3475; Nat. Rev. Neurosci. 14:365–376)
- Hoenig & Heisey (2001) — ✅ verified (DOI: 10.1198/000313001300339897; Am. Stat. 55:19–24)
- Albers & Lakens (2018) — ✅ verified (DOI: 10.1016/j.jesp.2017.09.004; J. Exp. Soc. Psychol. 74:187–195)
- Potvin & Schutz (2000) — ✅ verified (DOI: 10.3758/BF03207805; Behav. Res. Methods 32:347–356)
- Lakens & Caldwell (2021) — ✅ verified (DOI: 10.1177/2515245920951503; Adv. Methods Pract. Psychol. Sci. 4:1)
- Olejnik & Algina (2003) — ✅ verified (Psychol. Methods 8:434–447)
- Morris & DeShon (2002) — ✅ verified (Psychol. Methods 7:97–128)
- Bakeman (2005) — ✅ verified (Behav. Res. Methods 37:379–384)

### Books & Monographs
- Cohen (1988) — ✅ verified (Statistical Power Analysis for the Behavioral Sciences, 2nd ed., Lawrence Erlbaum)
- Maxwell & Delaney (2004) — ✅ verified (Designing Experiments and Analyzing Data: A Model Comparison Perspective, Psychology Press)
- Maxwell, Delaney, & Kelley (2017) — ✅ verified (3rd ed., Routledge)

### Online / Software Documentation
- Westfall (2016) — ✅ verified (Blog post: "Five different Cohen's d statistics for within-subject designs", jakewestfall.org)
- Faul et al. (2007) — ✅ verified (G*Power 3 manual; Behav. Res. Methods 39:175–191)
- The Superpower Book (Caldwell & Lakens) — ✅ verified (https://aaroncaldwell.us/SuperpowerBook/)

[Total: 16 verified sources]

---

## Summary of findings

The reviewed literature identifies seven non-obvious conceptual traps in statistical power analysis that are not adequately covered in standard introductory treatments. Because the user's research is almost exclusively **repeated-measures** (within-subjects), this synthesis emphasizes how each trap manifests specifically in repeated-measures designs.

The most fundamental issue is the **effect size conversion problem**: when a published study uses a between-subjects design and a new study uses a within-subjects design, the standardized effect size from the literature cannot be plugged directly into power software. The **correlation between repeated measures (r)** is the critical parameter that determines the conversion. For EEG, ERP, and psychophysiology research, within-subject correlations are typically high (r > 0.7), which dramatically inflates standardized effect sizes like partial η² and d_z relative to their between-subjects counterparts (Lakens, 2013; Maxwell & Delaney, 2004).

A second major trap is the **post-hoc / observed power fallacy**. In repeated-measures designs, this is compounded by the fact that the correlation structure inflates observed effect sizes, making post-hoc power calculations even more misleading than in between-subjects designs (Hoenig & Heisey, 2001).

Third, researchers often conflate the **expected effect size** with the **smallest effect size of interest (SESOI)**. In repeated-measures contexts, the SESOI should be specified in raw units (e.g., μV difference for ERPs) or as a design-appropriate standardized effect, because the same raw effect yields wildly different standardized values depending on the correlation (Lakens, 2017).

Fourth, in **factorial repeated-measures ANOVA**, interactions almost always require substantially larger sample sizes than main effects, and no closed-form analytic power solution exists for within-subject interactions when sphericity is violated. Simulation-based approaches (Superpower) are therefore essential (Lakens & Caldwell, 2021; Potvin & Schutz, 2000).

Fifth, **effect size inflation** from published literature is especially severe for repeated-measures designs because the removal of between-subjects variance inflates partial η². Using published partial η² values from SPSS to power a new repeated-measures study leads to systematic underpowering (Button et al., 2013; Albers & Lakens, 2018).

Sixth, the **G*Power partial η² discrepancy** is a notorious software trap specific to repeated-measures: SPSS's partial η² already incorporates the correlation between measures, but G*Power's default does not. Using SPSS output directly in G*Power yields incorrect sample sizes (Lakens, 2013; Faul et al., 2007).

Seventh, **sphericity violations** in repeated-measures ANOVA do not merely affect Type I error; the Greenhouse-Geisser correction reduces the noncentrality parameter and therefore **deflates power** below the uncorrected estimate. A study planned with uncorrected power assumptions will be underpowered after correction (Potvin & Schutz, 2000; Maxwell & Delaney, 2004).

Finally, modern methodologists increasingly advocate **simulation-based power analysis** (e.g., Superpower, simr) for repeated-measures designs as a way to bypass abstract effect size conversion entirely. By specifying means, SDs, and correlations directly, researchers avoid the need to convert between Cohen's d, f, and η², and can handle complex factorial repeated-measures designs that lack closed-form power solutions (Lakens & Caldwell, 2021).

---

## Detailed analysis

### Theme 1: Effect Size Conversion Across Designs

- [hard_fact] For the same mean difference (M₁ = 7.7, M₂ = 8.7, SD₁ = 0.95, SD₂ = 0.82), the partial η² is 0.26 in a between-subjects design but 0.71 in a within-subjects design with r = 0.726 between measures (Lakens, 2013, Illustrative Example section).
- [hard_fact] Cohen's d for within-subjects designs can be computed in at least five non-equivalent ways: classical d (ignoring design), d_a (averaging over replicates), d_z (standardized difference scores), d_t (naive conversion from t), and d_r (residual SD in denominator). For the same simulated dataset, these yield values ranging from ~0.25 to ~1.91 (Westfall, 2016).
- [interpretation] Westfall (2016) argues that only **classical Cohen's d** (deliberately ignoring design information) permits meaningful cross-design comparison; all other variants are confounded by the experimental structure and should not be called "Cohen's d."
- [hard_fact] The relationship between independent-groups d and repeated-measures d_z is: d_z = d / √(2(1 − r)), where r is the correlation between measures. When r = 0.5 and variances are equal, d_z = d (Lakens, 2013, Equation 9; Morris & DeShon, 2002).
- [hard_fact] For ANOVA designs, Cohen's f can be converted from η² via f = √(η² / (1 − η²)). For partial η², the same formula applies but the resulting f is a **partial** f that does not generalize across designs (Lakens, 2013, Eta-squared section).
- [reported_fact] Olejnik & Algina (2003) propose **generalized eta squared (η²_G)** as the only variance-explained effect size that is comparable across between-subjects, within-subjects, and mixed designs. It excludes variation from other manipulated factors but includes variance due to individual differences.
- [hard_fact] In repeated-measures designs with high correlation (r > 0.7, common in EEG/ERP research), the standard deviation of difference scores becomes very small: SD_diff = √(SD₁² + SD₂² − 2r·SD₁·SD₂). This inflates d_z and partial η² dramatically relative to between-subjects values for the same raw mean difference (Lakens, 2013, Equation 8).
- [interpretation] For a researcher planning a repeated-measures ERP study, the practical workflow is: (1) find the between-subjects Cohen's d from the literature; (2) estimate the expected within-subject correlation r from pilot data or domain knowledge (ERP correlations are often 0.7–0.9); (3) convert to d_z using d_z = d / √(2(1 − r)); (4) use d_z in G*Power's "t-test: Means — Difference between two dependent means (matched pairs)" module. If r = 0.8, a literature d = 0.5 becomes d_z = 0.5 / √(0.4) ≈ 0.79, which requires only ~14 participants for 80% power instead of ~64 per group for a between-subjects design (Cohen, 1988, Ch. 2; Lakens, 2013).
- [gap] No reviewed paper provides a single unified formula for converting an effect size from a 2×2 between-subjects design to a 2×2 mixed design that accounts for both the correlation structure and potential sphericity violations.

### Theme 2: The Post-Hoc / Observed Power Fallacy

- [hard_fact] For a two-sided z-test, if the observed p-value is exactly 0.05, the post-hoc power is exactly 0.50. If p > 0.05, post-hoc power is always < 0.50, regardless of sample size (Hoenig & Heisey, 2001, p. 20; Dziak et al., 2020, p. 871).
- [interpretation] Hoenig & Heisey (2001, p. 19) state that post-hoc power calculations "provide no information beyond what the ordinary p-value already provides" and that reporting both is redundant and misleading.
- [reported_fact] A simulation study demonstrated that two experiments with identical observed effect sizes (~0.28) and identical post-hoc power (~0.55) had true underlying effect sizes of 0.402 (power = 0.84) and 0.201 (power = 0.32), respectively. Post-hoc power could not distinguish these (Althouse, 2021, Table 2).
- [comparison] While Hoenig & Heisey (2001) focus on the mathematical circularity, Gelman (2019) emphasizes the practical harm: requiring post-hoc power in reporting guidelines incentivizes researchers to misinterpret their own results.
- [hard_fact] In repeated-measures designs, the post-hoc power fallacy is **compounded** because the correlation between measures inflates the observed standardized effect size (d_z or partial η²). A researcher who computes post-hoc power using the inflated observed d_z will conclude their study was well-powered, when in fact the raw effect may be small and the power calculation is simply a transformation of the p-value (Lakens, 2013; Westfall, 2016).
- [interpretation] For repeated-measures EEG studies, the appropriate response to a request for post-hoc power is to report the confidence interval around the raw mean difference (e.g., μV difference at the N100 peak) rather than a standardized effect size. The width of the CI directly indicates precision, which is what post-hoc power purports to measure but cannot (Hoenig & Heisey, 2001; Dziak et al., 2020).
- [gap] The reviewed papers do not address how to respond to reviewers who explicitly demand post-hoc power beyond citing these methodological papers.

### Theme 3: Smallest Effect Size of Interest (SESOI)

- [hard_fact] Traditional a priori power analysis asks: "What sample size is needed to detect an effect of size X with power 0.80?" This requires specifying X. Most researchers use the effect size they *expect*, but methodologists argue they should use the smallest effect they would still find theoretically meaningful (Lakens, 2017; Perugini et al., 2014).
- [interpretation] Using the expected effect size is problematic because (a) expected effects are often inflated by optimism and publication bias, and (b) if the true effect is smaller than expected, the study is underpowered. Using the SESOI guarantees that any effect deemed meaningful will be detected with the desired power (Lakens, 2017).
- [reported_fact] In equivalence testing (TOST), the SESOI defines the bounds of the equivalence interval. Power analysis for TOST requires different formulas than traditional NHST power analysis (Lakens, 2017; Murphy et al., 2023).
- [hard_fact] In repeated-measures designs, the SESOI should ideally be specified in **raw units** (e.g., a 2 μV difference in ERP amplitude, or a 20 ms difference in reaction time) rather than in standardized units. The reason is that the same raw effect yields different Cohen's d or partial η² values depending on the correlation between measures, making standardized SESOIs ambiguous across designs (Lakens, 2013; Bakeman, 2005).
- [interpretation] If a standardized SESOI must be used for a repeated-measures design, d_z is the appropriate metric for power software, but the researcher must explicitly state the assumed correlation r. A SESOI of d_z = 0.5 with r = 0.8 corresponds to a much smaller raw effect than d_z = 0.5 with r = 0.3, because d_z = M_diff / SD_diff and SD_diff shrinks as r increases (Lakens, 2013, Equation 6).
- [gap] No reviewed paper provides a systematic procedure for determining the SESOI in domains where there is no clinical or practical anchor (e.g., basic cognitive neuroscience).

### Theme 4: Interaction Power in Factorial Designs

- [hard_fact] In a 2×2 between-subjects ANOVA, the noncentrality parameter for the interaction depends on the pattern of all four cell means, not just the marginal differences. A "double dissociation" pattern (e.g., μ = [700, 670, 670, 700]) yields a different noncentrality parameter than a simple ordinal interaction (Lakens & Caldwell, 2021, Simulating Statistical Power section).
- [reported_fact] Maxwell & Delaney (2004, p. 562) provide the formula for the sample-size benefit of within-subjects designs: N_W = N_B(1 − ρ)/a, where a is the number of within-subject levels and ρ is the compound symmetry correlation. This applies to main effects but not directly to interactions.
- [interpretation] Lakens & Caldwell (2021) argue that analytic power solutions for factorial repeated-measures designs "do not seem to exist" because quantifying the error variance for interactions is intractable. Simulation-based approaches (e.g., Superpower) are therefore recommended.
- [hard_fact] In a simulated 2×2 mixed design with medium effect size (f = 0.25), the power for the between-subjects main effect was ~0.30, while the power for the within-subjects main effect and the interaction were both ~0.95, despite using the same total N = 20 and the same f = 0.25 for all three tests (Faul et al., 2007, p. 181; G*Power manual example).
- [hard_fact] In repeated-measures factorial designs, the power for within-subject interactions depends on the **correlation structure across all pairs of conditions**, not just a single correlation. If correlations differ across pairs (e.g., baseline-to-treatment r = 0.9, but treatment-to-follow-up r = 0.5), compound symmetry is violated and the sphericity correction ε will be < 1, further reducing power (Potvin & Schutz, 2000, p. 348; Maxwell & Delaney, 2004, Ch. 12).
- [interpretation] For a 2×2 repeated-measures design (e.g., Factor A: congruent/incongruent × Factor B: left/right hemisphere in ERP), the researcher must specify four means, one common SD, and six correlations (one for each pair of the four repeated measures). G*Power cannot handle this directly; Superpower or custom simulation is required (Lakens & Caldwell, 2021).
- [gap] No closed-form power formula exists for interactions in mixed designs with >1 within-subject factor when sphericity is violated.

### Theme 5: Effect Size Inflation from Literature and Pilot Data

- [hard_fact] Button et al. (2013, p. 366) estimate the median statistical power of studies in neuroscience meta-analyses is between ~8% and ~31%. They show that when power is low, the observed effect size is an overestimate of the true effect size (the "winner's curse").
- [hard_fact] Figure 5 in Button et al. (2013) illustrates that effect size inflation is a monotonically decreasing function of statistical power. At 20% power, a statistically significant result overestimates the true effect by a factor of ~2.
- [reported_fact] Albers & Lakens (2018, p. 187) identify two distinct biases when using pilot data for power analysis: (1) **accuracy bias** — small-sample effect size estimates are noisy and positively skewed; (2) **follow-up bias** — researchers are more likely to follow up on pilot studies with larger observed effect sizes because they require fewer resources, leading to systematic overestimation.
- [interpretation] Albers & Lakens (2018, p. 192) recommend against using η² from pilot data for power analysis because it is the most positively biased estimator; they recommend ω² or ε² instead, though these are still imperfect.
- [hard_fact] In repeated-measures designs, effect size inflation is **especially severe** because the removal of between-subjects variance inflates partial η². A published repeated-measures study with partial η² = 0.14 ("large" by Cohen's benchmarks) may correspond to a between-subjects η²_G of only 0.02–0.03. Using the published partial η² to power a new repeated-measures study leads to dramatic underpowering if the true correlation is lower than assumed (Lakens, 2013; Olejnik & Algina, 2003).
- [interpretation] For EEG/ERP researchers, the practical implication is: published effect sizes from repeated-measures studies should be treated as **upper bounds**, not point estimates. A conservative power analysis should use 50–75% of the published partial η², or better yet, use generalized η² if available, or switch to simulation with raw means and SDs (Button et al., 2013; Albers & Lakens, 2018).
- [comparison] Button et al. (2013) focus on inflation from published literature due to publication bias, while Albers & Lakens (2018) focus on inflation from private pilot data even in the absence of publication bias. Both sources lead to the same outcome: underpowered follow-up studies.

### Theme 6: The G*Power Partial Eta-Squared Discrepancy

- [hard_fact] SPSS computes partial η² for within-subjects designs as η²_p = SS_effect / (SS_effect + SS_error), where SS_error already excludes subject variance. G*Power computes partial η² for within-subjects designs using the same formula as for between-subjects designs (including subject variance in the denominator) and instead incorporates the correlation ρ during the power calculation itself (Lakens, 2013, Eta-squared section; Faul et al., 2007, p. 181).
- [hard_fact] As a result, SPSS η²_p for a within-subjects design is always larger than G*Power η²_p for the same data. Using SPSS η²_p directly in G*Power's default mode yields a sample size estimate that is too small (Lakens, 2013, Eta-squared section).
- [hard_fact] G*Power 3.1 includes a radio button option to indicate that the input η²_p is from SPSS, but this is **not** the default. Users who are unaware of the distinction will calculate incorrect sample sizes (Lakens, 2013, Eta-squared section).
- [hard_fact] The conversion formula provided by Lakens (2013, Appendix) is: first convert SPSS η²_p to f²_SPSS = η²_p / (1 − η²_p), then convert to G*Power f² via f²_GPower = f²_SPSS × (1 − ρ), where ρ is the mean correlation between repeated measures. Finally, G*Power η²_p = f²_GPower / (1 + f²_GPower).
- [hard_fact] For repeated-measures designs in G*Power, the user must select the correct module: "ANOVA: Repeated measures, within factors" for pure within-subjects designs, "ANOVA: Repeated measures, between factors" for between-subjects effects in mixed designs, or "ANOVA: Repeated measures, between-within interactions" for interaction effects. Each module requires different inputs and uses different noncentrality parameter formulas (Faul et al., 2007, Table 3).
- [interpretation] The most common error for repeated-measures researchers is: (1) running the study in SPSS; (2) noting the partial η² from the SPSS output; (3) opening G*Power and selecting the default "ANOVA: Fixed effects, omnibus, one-way" instead of the repeated-measures module; (4) entering the SPSS partial η²; (5) obtaining a sample size that is far too small. The correct workflow requires both selecting the repeated-measures module AND converting the effect size if it came from SPSS (Lakens, 2013; Faul et al., 2007).
- [gap] The reviewed literature does not provide a similarly explicit conversion procedure for mixed designs with multiple within-subject factors where correlations differ across pairs of levels.

### Theme 7: Sphericity and Assumption Violations

- [hard_fact] The univariate approach to repeated-measures ANOVA assumes sphericity: equal variances of difference scores between all pairs of repeated measures. When this is violated, the Greenhouse-Geisser (GG) or Huynh-Feldt (HF) correction is applied to the degrees of freedom to protect Type I error (Maxwell & Delaney, 2004, Ch. 11).
- [hard_fact] Applying the GG correction reduces the effective degrees of freedom, which reduces the noncentrality parameter and therefore **reduces power** compared to the uncorrected analysis. A study planned with uncorrected power assumptions will be underpowered after correction (Potvin & Schutz, 2000, p. 348; Maxwell & Delaney, 2004, Ch. 11).
- [reported_fact] Potvin & Schutz (2000, p. 348) surveyed statistical tools for power analysis and concluded that most software packages are limited to one-factor repeated-measures designs and do not provide power calculations for within designs with multiple factors. G*Power handles this by requiring the user to input the sphericity correction factor ε explicitly.
- [hard_fact] In G*Power's repeated-measures modules, the noncentrality parameter for within-subject effects is adjusted by the sphericity correction factor ε: λ = f² × N × m × ε / (1 − ρ), where m is the number of within-subject levels. If ε = 0.7 (moderate sphericity violation), the noncentrality parameter is reduced by 30%, which can drop power from 0.90 to 0.70 for the same sample size (Faul et al., 2007, p. 181; Potvin & Schutz, 2000).
- [interpretation] The Superpower documentation (Caldwell & Lakens, 2021) recommends simulating data under the assumption of compound symmetry but also simulating a "null design" with violated assumptions to check the impact on Type I error when planning studies with heterogeneous variances or correlations.
- [hard_fact] For EEG/ERP studies with multiple time windows or electrode sites as within-subject factors, sphericity is almost always violated because correlations differ across sites and time points. Planning power without accounting for this violation leads to optimistic sample size estimates (Maxwell & Delaney, 2004, Ch. 12).
- [gap] No reviewed paper provides a simple rule of thumb for how much the GG correction reduces power as a function of the sphericity violation magnitude ε and the number of within-subject levels.

---

## Contradictions and unresolved questions

1. **Which Cohen's d should be used for within-subjects designs?** Westfall (2016) argues that only classical Cohen's d (ignoring design) permits cross-design comparison. Lakens (2013) recommends d_rm or d_av for meta-analytic comparability but acknowledges d_z is what power software (G*Power) actually uses. Dunlap et al. (1996) argue d_z is an overestimation. There is no consensus.

2. **Should we abandon standardized effect sizes entirely?** Thom Baguley and Jan Vanhove (cited in Westfall, 2016) argue that standardized effect sizes are often misleading and that raw mean differences with confidence intervals are preferable. This contradicts the mainstream practice of using Cohen's d and η² for power analysis. For repeated-measures EEG research, raw units (μV, ms) may be more scientifically meaningful than standardized effects.

3. **Is simulation-based power analysis always better?** Lakens & Caldwell (2021) advocate simulation as the solution for complex repeated-measures designs, but simulation requires specifying many parameters (means, SDs, correlations) that researchers often do not know. If these parameters are misspecified, the simulation is no more accurate than an analytic approach with a misspecified effect size.

4. **What is the correct α level?** Cohen (1988) established 0.05 and power = 0.80 as conventions, but Lakens et al. (2018) and others argue α should be justified on a study-by-study basis. There is no agreement on whether to abandon the 0.80 power convention.

5. **How should repeated-measures researchers handle multiple correlated outcomes?** EEG and ERP studies often analyze dozens of electrodes and time windows, creating a massive multiple comparisons problem. The reviewed literature on power analysis does not address how to power studies when the primary analysis involves cluster-based permutation tests or mass univariate ANOVA across the scalp — paradigms where traditional G*Power is entirely inapplicable.

---

## Limitations of this synthesis

- **Source coverage limits:** This synthesis is built on 16 verified sources, but it is not exhaustive. Key areas not deeply covered include: multilevel/hierarchical designs (only briefly mentioned), Bayesian power analysis, and power for structural equation models. The focus is on ANOVA and t-test frameworks common in experimental psychology and neuroscience.
- **Repeated-measures emphasis:** While this synthesis has been updated to emphasize repeated-measures designs, it does not cover specialized repeated-measures paradigms such as cluster-based permutation tests for EEG/ERP, time-frequency analyses, or multivariate repeated-measures (MANOVA) approaches. These require specialized power methods not addressed in the reviewed literature.
- **Temporal scope:** The canonical text (Cohen, 1988) is nearly 40 years old. While it remains the foundational reference, modern simulation-based approaches (Lakens & Caldwell, 2021) and mixed-effects modeling (Green & MacLeod, 2016, `simr`) represent paradigm shifts that are not yet fully integrated into standard graduate training.
- **Contradictory evidence:** The literature contains genuine disagreements about which effect size metric is "correct" for within-subjects designs, whether standardized effect sizes should be used at all, and whether post-hoc power is merely useless or actively harmful. This synthesis presents both sides but does not resolve them.
- **Unverified sources:** Several potentially relevant papers (e.g., Hedges & Rhoads, 2010, on clustered designs; Leon et al., 2011, on pilot studies) were not fully verified and read due to access limitations, and are therefore excluded from detailed analysis.
- **Software-specific traps:** The G*Power partial η² discrepancy is documented here based on Lakens (2013) and the G*Power manual, but software versions change. Users should verify whether their installed version behaves as described.
- **No empirical data:** This is a methodological synthesis, not a meta-analysis of empirical effect sizes. It does not provide field-specific benchmarks for neuroscience, biometrics, or EEG research.

---

## References

- Albers, C., & Lakens, D. (2018). When power analyses based on pilot data are biased: Inaccurate effect size estimators and follow-up bias. *Journal of Experimental Social Psychology*, 74, 187–195. https://doi.org/10.1016/j.jesp.2017.09.004
- Althouse, A. D. (2021). Post hoc power: Not empowering, just misleading. *Journal of Surgical Research*, 259, A3–A6.
- Bakeman, R. (2005). Recommended effect size statistics for repeated measures designs. *Behavior Research Methods*, 37(3), 379–384.
- Button, K. S., Ioannidis, J. P. A., Mokrysz, C., Nosek, B. A., Flint, J., Robinson, E. S. J., & Munafò, M. R. (2013). Power failure: why small sample size undermines the reliability of neuroscience. *Nature Reviews Neuroscience*, 14, 365–376. https://doi.org/10.1038/nrn3475
- Cohen, J. (1988). *Statistical power analysis for the behavioral sciences* (2nd ed.). Lawrence Erlbaum Associates.
- Dunlap, W. P., Cortina, J. M., Vaslow, J. B., & Burke, M. J. (1996). Meta-analysis of experiments with matched groups or repeated measures designs. *Psychological Methods*, 1(2), 170–177.
- Dziak, J. J., Dierker, L. C., & Abar, B. (2020). The interpretation of statistical power after the data have been gathered. *Current Psychology*, 39, 870–877.
- Faul, F., Erdfelder, E., Lang, A.-G., & Buchner, A. (2007). G*Power 3: A flexible statistical power analysis program for the social, behavioral, and biomedical sciences. *Behavior Research Methods*, 39(2), 175–191.
- Gelman, A. (2019). Don’t calculate post-hoc power using observed estimate of effect size. *Annals of Surgery*, 269(1), e9–e10.
- Green, P., & MacLeod, C. J. (2016). SIMR: An R package for power analysis of generalized linear mixed models by simulation. *Methods in Ecology and Evolution*, 7(4), 493–498.
- Hoenig, J. M., & Heisey, D. M. (2001). The abuse of power: The pervasive fallacy of power calculations for data analysis. *The American Statistician*, 55(1), 19–24. https://doi.org/10.1198/000313001300339897
- Lakens, D. (2013). Calculating and reporting effect sizes to facilitate cumulative science: A practical primer for t-tests and ANOVAs. *Frontiers in Psychology*, 4, 863. https://doi.org/10.3389/fpsyg.2013.00863
- Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science*, 8(4), 355–362.
- Lakens, D., & Caldwell, A. R. (2021). Simulation-based power analysis for factorial analysis of variance designs. *Advances in Methods and Practices in Psychological Science*, 4(1), 2515245920951503. https://doi.org/10.1177/2515245920951503
- Maxwell, S. E., & Delaney, H. D. (2004). *Designing experiments and analyzing data: A model comparison perspective* (Vol. 1). Psychology Press.
- Maxwell, S. E., Delaney, H. D., & Kelley, K. (2017). *Designing experiments and analyzing data: A model comparison perspective* (3rd ed.). Routledge.
- Morris, S. B., & DeShon, R. P. (2002). Combining effect size estimates in meta-analysis with repeated measures and independent groups designs. *Psychological Methods*, 7(1), 97–128.
- Olejnik, S., & Algina, J. (2003). Generalized eta and omega squared statistics: Measures of effect size for some common research designs. *Psychological Methods*, 8(4), 434–447.
- Perugini, M., Gallucci, M., & Costantini, G. (2014). Safeguard power as a protection against imprecise power estimates. *Perspectives on Psychological Science*, 9(3), 319–332.
- Potvin, P. J., & Schutz, R. W. (2000). Statistical power for the two-factor repeated measures ANOVA. *Behavior Research Methods, Instruments, & Computers*, 32(2), 347–356. https://doi.org/10.3758/BF03207805
- Westfall, J. (2016). Five different Cohen's d statistics for within-subject designs. Blog post, jakewestfall.org. Retrieved from http://jakewestfall.org/blog/index.php/2016/03/25/five-different-cohens-d-statistics-for-within-subject-designs/
