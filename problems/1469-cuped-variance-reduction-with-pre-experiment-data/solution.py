import numpy as np


def cuped_theta(y, x):
    # TODO: sum((x - x_mean)(y - y_mean)) / sum((x - x_mean)^2), pooled over all units
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    denom = sum((x - x_mean)**2)
    if denom == 0:
        return 0.
    
    return sum((x - x_mean) * (y - y_mean)) / denom


def cuped_adjust(y, x, theta, x_mean):
    return y - theta * (x - x_mean)


def ab_estimate(y_t, y_c):
    # TODO: (difference in means, Welch standard error with ddof=1)
    diff = np.mean(y_t) - np.mean(y_c)
    var_t = np.var(y_t, ddof=1)
    var_c = np.var(y_c, ddof=1)
    se = np.sqrt(var_t / len(y_t) + var_c / len(y_c))
    return diff, se


def cuped_ab(y_t, x_t, y_c, x_c):
    # TODO: {'diff_raw', 'se_raw', 'diff_cuped', 'se_cuped', 'theta', 'variance_reduction'} rounded to 6 decimals
    # Calculate raw values
    diff_raw, se_raw = ab_estimate(y_t, y_c)

    # CUPED adjustments
    x_pooled = np.concatenate((x_t, x_c), axis=-1)
    y_pooled = np.concatenate((y_t, y_c), axis=-1)
    theta = cuped_theta(y_pooled, x_pooled)

    x_pooled_mean = np.mean(x_pooled)
    y_t_adj = cuped_adjust(y_t, x_t, theta, x_pooled_mean)
    y_c_adj = cuped_adjust(y_c, x_c, theta, x_pooled_mean)

    diff_cuped, se_cuped = ab_estimate(y_t_adj, y_c_adj)

    # Variance reduction
    y_adj_pooled = np.concatenate((y_t_adj, y_c_adj), axis=-1)
    variance_reduction = 1 - np.var(y_adj_pooled, ddof=1) / np.var(y_pooled, ddof=1)

    return dict(
        diff_raw=round(diff_raw, 6),
        se_raw=round(se_raw, 6),
        diff_cuped=round(diff_cuped, 6),
        se_cuped=round(se_cuped, 6),
        theta=round(theta, 6),
        variance_reduction=round(variance_reduction, 6)
        )

def sample_size_multiplier(rho):
    return 1 - rho**2
