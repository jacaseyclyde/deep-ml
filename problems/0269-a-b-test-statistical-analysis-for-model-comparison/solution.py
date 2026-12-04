import numpy as np
from scipy.stats import norm

def analyze_ab_test(control_outcomes: list, treatment_outcomes: list, confidence_level: float = 0.95, min_detectable_effect: float = 0.02) -> dict:
    """
    Analyze A/B test results for model comparison with statistical rigor.
    
    Args:
        control_outcomes: List of binary outcomes (0 or 1) for control group
        treatment_outcomes: List of binary outcomes (0 or 1) for treatment group
        confidence_level: Confidence level for statistical tests (default 0.95)
        min_detectable_effect: Minimum absolute effect size considered practically significant
    
    Returns:
        dict with statistical analysis results and recommendation
    """
    if len(control_outcomes) == 0 or len(treatment_outcomes) == 0:
        return dict()

    # compute the control and treatment rates
    control_rate = round(np.sum(control_outcomes) / len(control_outcomes), 4)
    treatment_rate = round(np.sum(treatment_outcomes) / len(treatment_outcomes), 4)

    # compute absolute and relative lift
    absolute_lift = round(treatment_rate - control_rate, 4)
    if control_rate == 0:
        if treatment_rate == 0:
            relative_lift = 0
        else:
            relative_lift = 'inf'
    else:       
        relative_lift = round(100 * absolute_lift / control_rate, 2)

    # experiment statistics
    ## z statistic
    pooled_outcomes = np.concatenate((control_outcomes, treatment_outcomes))
    pooled_rate = np.sum(pooled_outcomes) / len(pooled_outcomes)
    denom = np.sqrt(pooled_rate * (1 - pooled_rate) * (1 / len(control_outcomes) + 1 / (len(treatment_outcomes))))
    if denom == 0:
        z_statistic = 0.
    else:
        z_statistic = round(absolute_lift / denom, 4)

    ## p value
    p_value = round(2 * (1 - norm.cdf(np.abs(z_statistic))), 4)

    # confidence interval
    se = np.sqrt(control_rate * (1 - control_rate) / len(control_outcomes) + treatment_rate * (1 - treatment_rate) / len(treatment_outcomes))
    alpha = 1 - confidence_level
    z_alpha2 = norm.ppf(1 - alpha/2)
    confidence_interval = (round(absolute_lift - z_alpha2 * se, 4), round(absolute_lift + z_alpha2 * se, 4))

    # significance
    statistically_significant = p_value < alpha
    practically_significant = np.abs(absolute_lift) >= min_detectable_effect

    # sample size
    if min_detectable_effect <= 0:
        required_sample_size = 0
    else:
        q_pooled = (control_rate + treatment_rate) / 2
        required_sample_size = np.ceil((2 * ((z_alpha2 + 0.84) / min_detectable_effect)**2) * q_pooled * (1 - q_pooled))

    # recommendation
    if statistically_significant and practically_significant and absolute_lift > 0:
        recommendation = 'launch_treatment'
    elif statistically_significant and (not practically_significant or absolute_lift <= 0):
        recommendation = 'keep_control'
    else:
        recommendation = 'continue_testing'

    return dict(
        control_rate=control_rate,
        treatment_rate=treatment_rate,
        absolute_lift=absolute_lift,
        relative_lift_pct=relative_lift,
        z_statistic=z_statistic,
        p_value=p_value,
        confidence_interval=confidence_interval,
        statistically_significant=statistically_significant,
        practically_significant=practically_significant,
        required_sample_size=required_sample_size,
        recommendation=recommendation
    )
