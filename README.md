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

## What the data does not support

The [Health Bureau](https://data.gov.hk/en-data/dataset/hk-hhb-hhbvhis-vhis-standard-premium) explains that levies, payment-mode effects, discounts, smoker differences and health-risk loadings may not be reflected. Premiums may be changed at renewal. Do not interpret the age chart as a client's future trajectory, rank plans by value, or use these models to approve or deny cover.

For a next actuarial study, choose the outcome before choosing the method:

| Coursework | Defensible next experiment | Additional evidence needed |
|---|---|---|
| Bayesian learning | Partially pool schedule slopes across insurers; compare against the simple baseline on withheld products. | Product attributes and careful isolation of duplicate tariff families. |
| Risk theory and simulation | Simulate aggregate claims as frequency × severity and apply deductibles and limits. | Policy exposure, claim counts and amounts, benefits, expenses and reinsurance; a price table alone cannot identify these. |
| Survival modelling | Estimate time to first claim or lapse with right censoring. | Policy start/end dates, event indicators, dates and competing exits. |
| Time series | Backtest forecast premium revisions using rolling forecast origins. | Multiple archived schedules per product; a cross-section of ages is not a time series. |
| Deep learning / stochastic calculus | Only benchmark a neural model on a substantially richer portfolio; model discount-rate risk separately for long-duration liabilities. | Independent portfolio outcomes, dated cash flows and observable yield inputs, not merely more derived rows from the same tariff. |

For a different jurisdiction or non-health product, obtain its own labelled rates or exposure/claims data and revalidate. Do not repurpose this snapshot as a live insurer quotation service.
