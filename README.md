# Harbour: Hong Kong health insurance premium explorer

A client chooses a named Hong Kong VHIS Standard Plan, enters age at last birthday, and selects the sex and smoking categories used on the published schedule. The browser shows the standard annual premium, its monthly budget equivalent, a separate fitted-model estimate, and the age curve. No name, diagnosis, date of birth or identifier is needed. The app does not send profile selections to a server or save them.

## Run and reproduce

The static app already includes the built snapshot. From the repository root, run `python -m http.server 8000 -d web` and open `http://localhost:8000`. No API key, account or model server is required.

To reproduce the study, use Python 3 and `python -m pip install -r requirements.txt`, then `python build.py` and `python -m unittest -v`. The two official source files in `data/` are pinned; the tests check their SHA-256 digests, every exported tariff, the holdout design and twelve independently transcribed insurer-PDF prices. The build was tested with NumPy 2.5.5. Regeneration reads local snapshot files, not a changing URL.

## What is being predicted?

The [GeeksforGeeks tutorial](https://www.geeksforgeeks.org/machine-learning/medical-insurance-price-prediction-using-machine-learning-python/) regresses a response named `charges` on personal characteristics. Its label is ambiguous in the tutorial, but the [dataset documentation](https://rkabacoff.github.io/qacData/reference/insurance.html) defines it as individual medical costs billed by health insurance. There is no plan ID, premium schedule or benefit design. Even a high test score on charges cannot validate a quote for a client-selected product. We do not convert those dollars to HKD or transfer the fitted coefficients.

Instead, use the [Health Bureau annual standard premium database](https://data.gov.hk/en-data/dataset/hk-hhb-hhbvhis-vhis-standard-premium), [official premium JSON archive](https://www.vhis.gov.hk/public/data/plan-premium.zip), [Standard Plan directory](https://www.vhis.gov.hk/public/data/standard-plans.csv) and [data dictionary](https://www.vhis.gov.hk/public/data/vhis-standard-premium-data-dictionary.pdf). The target is HKD per year for a new application, not claims, a transaction price or the policyholder's eventual total payable. The primary output is an exact schedule match; the research estimate is a smoothed approximation. No missing tariff is silently filled for a client.

## Scope and parameter checks

Snapshot retrieved 5 December 2026. Join the directory and premium feed on the full certification number, not name. Keep HKD, attained-age, standalone Standard Plans with no directory remarks and all four published schedule categories complete and positive over ages 18–64. These restrictions avoid silently mixing age conventions, riders, superseded entries or missing cells. Directory inclusion is not a guarantee of application acceptance. The 26 IDs are not necessarily 26 distinct tariff designs.

| Test | Result in this snapshot |
|---|---|
| Coverage | 26 IDs × 47 attained ages × 2 sex categories × 2 smoking categories = 4,888 tariff cells. |
| Product sensitivity | At age 35, female non-smoker, published annual prices range from HK$2,371 to HK$5,147. Median across included IDs: HK$3,436.50. Benefits and conditions are not ranked. |
| Smoking sensitivity | In 20 of the 26 schedules, smoker and non-smoker rates are identical throughout the supported age range for both sex categories. Do not invent a universal surcharge; absence of a schedule difference is not an underwriting rule. |
| Independent units check | The [Bowtie premium schedule](https://www.vhis.gov.hk/doc/certifiedplan/sp/S00023/S00023-01-000-03-StandardPremium-Bilingual.pdf) quotes monthly. For a 35-year-old female non-smoker it shows HK$205, agreeing with the annual JSON value HK$2,460. All 12 checks across ages 25, 35, 45 and the four categories pass. |

## Modelling experiment

Fit each product/sex/smoking schedule separately, allowing product-specific interactions rather than assuming a common tobacco or age effect. Compare a within-profile median, linear interpolation, and a continuous piecewise-linear regression of log premium on age with hinge basis functions. The latter uses a fixed ridge penalty of 0.005 on slopes, not the intercept: a Gaussian-prior maximum-a-posteriori interpretation, not a fully Bayesian posterior or a calibrated prediction interval. The back-transformed fitted log rate is a geometric-scale approximation, not an expected claim cost.

Hold ages 30–32, 45–47 and 58–60 out across every plan and profile. On the remaining ages, withhold 23–25, 38–40 and 52–54 for tuning. Candidate knot spacings 3, 5 and 8 years gave tuning MAEs of HK$75.02, HK$76.08 and HK$99.14. Choose 3 by tuning MAE; then refit on all non-test ages before test scoring. This prevents identical smoker and non-smoker rows at a held-out age leaking across the split. It measures within-product interpolation only. Published step changes and repeated tariff designs make the 936 test cells statistically dependent.

| Method | Test MAE (HKD/year) | RMSE (HKD/year) | Mean absolute percentage error |
|---|---:|---:|---:|
| Within-profile median | 2,262.09 | 3,036.80 | 37.34% |
| Log-premium spline | 120.71 | 491.35 | 1.75% |
| Linear interpolation | 116.67 | 483.18 | 1.68% |

For VHIS Standard Care at age 60, interpolation produced HK$14,566.50 vs HK$9,666 published. The difference of HK$4,900.50 illustrates why average error should not be read as a worst-case bound. For visualisation only, the deployed spline is refitted on all 47 ages. Its displayed value for any age is not a held-out prediction. The lookup is not a competitor in the held-out model test: it cannot return an intentionally withheld cell.

## Bayesian hierarchical plan model

Open Model lab → Borrowing strength across plans. Choose no rates or three observed rates for the current plan/profile. Both scenarios deliberately hide the target tariff family from training, including exact copies with other IDs. This is separate from the client-facing official lookup and the single-plan fitted spline.

**Hierarchy.** For each sex/smoking category, the latent 47-vector of annual log premiums for family j follows a multivariate normal distribution with a shared mean age curve and covariance. Give the shared mean a normal prior conditional on covariance, and give the covariance an inverse-Wishart prior. Marginalising both gives an exact multivariate Student-t predictive distribution for a new plan curve. Conditioning that distribution on the plan’s observed log rates at 25, 40 and 55 shifts predictions towards that plan at ages with similar cross-plan variation. Distinct plans, not 4,888 tariff cells, are the units informing the hyperparameters. Categories are fitted separately; the model does not infer a causal smoking or sex effect.

**Reproducible prior.** The log-scale prior mean at age a is log(3500) + 0.035(a−35), with strength 0.1 family. Prior degrees of freedom are d+3 for d=47. Expected covariance between ages a,b is 0.30² exp(−|a−b|/10), plus 0.05² on the diagonal; the inverse-Wishart scale matrix is twice this covariance. These are fixed modelling assumptions, not estimated from the test families. Return the exponentiated log-scale median and the 5th/95th percentiles. Anchors are exact observed tariff cells, so they have no predictive uncertainty once supplied.

**Test design.** Collapse 26 plan IDs to 24 exact full-schedule families. Hold one family out, fit the hierarchy using the other 23, and evaluate both evidence scenarios on the same remaining 44 ages per profile: 24 × 4 × 44 = 4,224 scored cells. Three-rate baselines see the identical anchors. Plan-only interpolation uses constant endpoint extrapolation; rescaled peer median multiplies the peer age curve by the median target-to-peer ratio at the three anchors. None of the three target rates is included in scoring. This is not the earlier blocked-age experiment.

| Evidence from withheld plan | Method | MAE (HKD/year) | Empirical coverage of 90% interval |
|---|---|---:|---:|
| None | Hierarchical Bayes | 995.18 | 90.67% |
| None | Median of peer tariffs at each age | 1,013.34 | Not estimated |
| Three rates | Hierarchical Bayes | 234.97 | 96.52% |
| Three rates | Rescaled peer median | 359.32 | Not estimated |
| Three rates | Plan-only interpolation | 569.33 | Not estimated |

With no rates the model has little advantage over a peer median and cannot identify the target’s pricing strategy. Three anchor rates help it recover the missing curve; intervals are conservative in aggregate in this test. Coverage is marginal across correlated cells, not a simultaneous band, an individual guarantee, or proof of calibration on another year's plans. Near-duplicate tariffs and shared insurers may still make this easier than predicting an entirely new insurer or product class. The model predicts published schedule differences, not underwriting decisions.

## What the data does not support

### Survival analysis for policy lapse

The [VHIS data dictionary](https://www.vhis.gov.hk/public/data/vhis-standard-premium-data-dictionary.pdf) defines published tariffs, not cancellations, exposures or follow-up. We reuse the same 26 certification IDs as grouping keys, not price cells as policyholders. The premium hierarchy estimates prices; the survival hierarchy has its own outcome, likelihood and priors. An insurer's published price, its schedule effective date, and the absence of a rate do not establish that a policy lapsed. The model does not claim that a higher premium causes lapse.

**Model.** From policy issue, follow the first lapse or independent administrative censoring, for up to five policy years. Within each one-year tenure band j, plan i has constant hazard h(i,j). If there are D lapses and E policy-years exposed, the likelihood is proportional to h^D exp(−E h). We use h(i,j) | b(j) ~ Gamma(shape=3, rate=b(j)), and independently b(j) ~ Gamma(shape=5, rate=0.12). Given b, the conditional posterior has shape 3+D and rate b+E: no exposure gives the peer-informed distribution, while long follow-up gives more weight to the plan's observed experience. Shape 3 fixes the amount of between-plan dispersion; it is an assumption, not a learned hyperparameter. Shared rates are integrated on a log grid and 6,000 posterior draws propagate uncertainty. We estimate the chance of lapsing during year j conditional on being in force at its start as 1−exp(−h(i,j)). Lapse-free survival from issue through year t is exp(−sum of hazards through t). Credible intervals describe uncertainty in these probabilities, not outcomes of individual clients.

**Run the simulated study:** `python lapse.py --demo`. A fixed seed generates 2,650 hypothetical policies across the same 26 IDs, generates event times from known hazards, and independently ends follow-up at an administrative cutoff. Published premiums, sex and smoking do not determine these fabricated events. Across 130 plan/year endpoints, the posterior median survival had 2.63 percentage points mean absolute error against the generating curve; 93.8% of true values lay in the nominal 90% pointwise intervals. This is a one-run recovery check under a compatible generator, not field validation or evidence about individual insurers. The browser intentionally names no real insurer in this panel.

**Run privately on genuine observations:** `python lapse.py --csv /private/policy_histories.csv > /private/lapse_summary.json`. This offline command emits plan-level summaries only; it does not change the app snapshot. Keep both input and output outside the checkout and never commit real records, even with pseudonyms. Include all eligible issued policies, not just cancellations or policies still active at extraction. Required columns (example rows below are fabricated):

```csv
policy_id,plan_id,followup_years,status
example-001,S00023-01-000-03,1.42,lapse
example-002,S00023-01-000-03,2.50,censored
```

Use unique pseudonymous IDs and exact plan certification IDs from the catalogue. Compute positive follow-up from issue to the effective lapse date for a lapse, or the last known in-force date for administrative censoring. Define the grace period and treatment of reinstatement consistently. A lapse at a year-end belongs to the year just completed; an observation beyond year five contributes five years of exposure but no later event. Supply a complete inception cohort: late entry, competing deaths/maturities, recurrent lapses or transfers require a different design. Do not silently relabel competing exits as administrative censoring. Estimates in bands with zero exposure come from the hierarchy, not that plan’s own records.

For production, check censoring and coding by plan, define competing risks, examine sensitivity to priors, then validate on a later issue cohort using event-time calibration and censoring-aware prediction error. To estimate premium associations, add dated renewal offers and actual premium changes before each risk interval; applying this single snapshot retrospectively would leak future information.

The [Health Bureau](https://data.gov.hk/en-data/dataset/hk-hhb-hhbvhis-vhis-standard-premium) explains that levies, payment-mode effects, discounts, smoker differences and health-risk loadings may not be reflected. Premiums may be changed at renewal. Do not interpret the age chart as a client's future trajectory, rank plans by value, or use these models to approve or deny cover.

For a next actuarial study, choose the outcome before choosing the method:

| Coursework | Defensible next experiment | Additional evidence needed |
|---|---|---|
| Bayesian learning | Extend the implemented hierarchy with plan attributes and validate on entire withheld insurers and later snapshots. | Comparable benefit definitions, insurer grouping and archived revisions. |
| Risk theory and simulation | Simulate aggregate claims as frequency × severity and apply deductibles and limits. | Policy exposure, claim counts and amounts, benefits, expenses and reinsurance; a price table alone cannot identify these. |
| Survival modelling | Validate the implemented first-lapse model on longitudinal experience and extend it to competing exits. | Complete inception cohorts, event and censoring dates and exit reasons. |
| Time series | Backtest forecast premium revisions using rolling forecast origins. | Multiple archived schedules per product; a cross-section of ages is not a time series. |
| Deep learning / stochastic calculus | Only benchmark a neural model on a substantially richer portfolio; model discount-rate risk separately for long-duration liabilities. | Independent portfolio outcomes, dated cash flows and observable yield inputs, not merely more derived rows from the same tariff. |

For a different jurisdiction or non-health product, obtain its own labelled rates or exposure/claims data and revalidate. Do not repurpose this snapshot as a live insurer quotation service.
