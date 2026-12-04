import math

def cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def inv_cdf_approx(p):
    if p < 0.5:
        p_calc = 1 - p
    else:
        p_calc = p

    t = math.sqrt(-2 * math.log(1 - p_calc))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308

    res = t - (c0 + c1 * t + c2 * t**2) / (1 + d1 * t + d2 * t**2 + d3 * t**3)

    if p < 0.5:
        return -res
    else:
        return res


def calculate_power(effect_size: float, sample_size_per_group: int, alpha: float = 0.05, two_tailed: bool = True) -> float:
    """
    Calculate statistical power for a two-sample z-test.
    
    Parameters:
    effect_size: Cohen's d (standardized effect size)
    sample_size_per_group: Number of observations per group
    alpha: Significance level (default 0.05)
    two_tailed: Whether the test is two-tailed (default True)
    
    Returns:
    Statistical power as a float rounded to 4 decimal places
    """
    lamb = effect_size * math.sqrt(sample_size_per_group / 2)
    if two_tailed:
        z_c = inv_cdf_approx(1 - alpha / 2)
        power = 1 - cdf(z_c - lamb) + cdf(-z_c - lamb)
    else:
        z_c = inv_cdf_approx(1 - alpha)
        power = 1 - cdf(z_c - lamb)

    return round(power, 4)