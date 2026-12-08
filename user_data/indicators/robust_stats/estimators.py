import numpy as np
import pandas as pd
from numba import njit, prange
from scipy import special
from typing import Union, Tuple, Optional


@njit(cache=True, fastmath=True)
def _mad_core(data: np.ndarray, center: float, constant: float = 1.4826) -> float:
    """
    Core MAD calculation using numba for speed.
    
    Parameters:
    -----------
    data : np.ndarray
        Input data array
    center : float
        Central value (typically median)
    constant : float
        Scaling constant (default 1.4826 for consistency with normal distribution)
    
    Returns:
    --------
    float : MAD value
    """
    abs_deviations = np.abs(data - center)
    mad = np.median(abs_deviations) * constant
    return mad


@njit(cache=True, fastmath=True)
def _mad_with_median(data: np.ndarray, constant: float = 1.4826) -> Tuple[float, float]:
    """
    Compute both median and MAD in one pass for efficiency.
    
    Parameters:
    -----------
    data : np.ndarray
        Input data array
    constant : float
        Scaling constant
    
    Returns:
    --------
    tuple : (median, mad)
    """
    median = np.median(data)
    mad = _mad_core(data, median, constant)
    return median, mad


def mad_estimator(data: Union[pd.Series, np.ndarray], 
                  constant: float = 1.4826,
                  return_median: bool = False) -> Union[float, Tuple[float, float]]:
    """
    Median Absolute Deviation (MAD) estimator - robust measure of scale.
    
    MAD = constant * median(|X_i - median(X)|)
    
    The default constant (1.4826) makes MAD consistent with the standard deviation
    for normally distributed data.
    
    Parameters:
    -----------
    data : pd.Series or np.ndarray
        Input data (single column)
    constant : float, default=1.4826
        Scaling constant for consistency with normal distribution
    return_median : bool, default=False
        If True, return both median and MAD as tuple
    
    Returns:
    --------
    float or tuple : MAD value, or (median, MAD) if return_median=True
    
    Examples:
    ---------
    >>> import pandas as pd
    >>> data = pd.Series([1, 2, 3, 4, 5, 100])
    >>> mad_estimator(data)
    2.9652
    >>> mad_estimator(data, return_median=True)
    (3.5, 2.9652)
    """
    if isinstance(data, pd.Series):
        arr = data.values
    else:
        arr = np.asarray(data)
    
    if len(arr) == 0:
        return np.nan if not return_median else (np.nan, np.nan)
    
    arr = arr[~np.isnan(arr)]
    
    if len(arr) == 0:
        return np.nan if not return_median else (np.nan, np.nan)
    
    if return_median:
        return _mad_with_median(arr, constant)
    else:
        median = np.median(arr)
        return _mad_core(arr, median, constant)


@njit(cache=True, fastmath=True)
def _sn_correction_factor(n: int) -> float:
    """
    Compute finite-sample correction factor cn for Sn estimator.
    
    Based on Akinshin (2022) prediction equations for n > 2.
    For n ≤ 2, returns 1.0.
    
    Parameters:
    -----------
    n : int
        Sample size
    
    Returns:
    --------
    float : Correction factor cn
    
    References:
    -----------
    Akinshin, A. (2022). Finite-sample Rousseeuw-Croux scale estimators.
    arXiv:2209.12268 [stat.ME]
    """
    if n <= 2:
        return 1.0
    
    if n % 2 == 1:
        cn = 1.0 + 0.7096 / n - 7.3604 / (n * n)
    else:
        cn = 1.0 + 0.0391 / n - 6.1719 / (n * n)
    
    return cn


@njit(cache=True, fastmath=True)
def _sn_core(data: np.ndarray, constant: float = 1.1926) -> float:
    """
    Core Sn calculation using numba for speed with finite-sample correction.
    
    Sn = cn × constant × lowmed_i(med_j(|x_i - x_j|))
    
    Parameters:
    -----------
    data : np.ndarray
        Input data array (should not contain NaN)
    constant : float
        Asymptotic scaling constant (default 1.1926 for consistency with normal distribution)
    
    Returns:
    --------
    float : Sn value with finite-sample bias correction
    
    References:
    -----------
    Rousseeuw & Croux (1993). Alternatives to the Median Absolute Deviation.
    Akinshin (2022). Finite-sample Rousseeuw-Croux scale estimators.
    """
    n = len(data)
    if n == 0:
        return np.nan
    if n == 1:
        return 0.0
    
    medians = np.empty(n, dtype=np.float64)
    
    for i in range(n):
        diffs = np.empty(n, dtype=np.float64)
        for j in range(n):
            diffs[j] = np.abs(data[i] - data[j])
        medians[i] = np.median(diffs)
    
    medians_sorted = np.sort(medians)
    lowmed_idx = (n + 1) // 2 - 1
    
    cn = _sn_correction_factor(n)
    
    return cn * constant * medians_sorted[lowmed_idx]


@njit(cache=True, fastmath=True)
def _qn_correction_factor(n: int) -> float:
    """
    Compute finite-sample correction factor dn for Qn estimator.
    
    Based on Akinshin (2022) prediction equations for n > 2.
    For n ≤ 2, returns 1.0.
    
    Parameters:
    -----------
    n : int
        Sample size
    
    Returns:
    --------
    float : Correction factor dn
    
    References:
    -----------
    Akinshin, A. (2022). Finite-sample Rousseeuw-Croux scale estimators.
    arXiv:2209.12268 [stat.ME]
    """
    if n <= 2:
        return 1.0
    
    if n % 2 == 1:
        dn = 1.0 - 1.6022 / n + 4.7453 / (n * n)
    else:
        dn = 1.0 - 3.6741 / n + 11.1030 / (n * n)
    
    return dn


@njit(cache=True, fastmath=True)
def _qn_core(data: np.ndarray, constant: float = 2.2191) -> float:
    """
    Core Qn calculation using numba for speed with finite-sample correction.
    
    Qn = dn × constant × {|xi - xj|; i < j}_(k)
    
    Parameters:
    -----------
    data : np.ndarray
        Input data array (should be sorted and not contain NaN)
    constant : float
        Asymptotic scaling constant (default 2.2191 for consistency with normal distribution)
    
    Returns:
    --------
    float : Qn value with finite-sample bias correction
    
    References:
    -----------
    Rousseeuw & Croux (1993). Alternatives to the Median Absolute Deviation.
    Akinshin (2022). Finite-sample Rousseeuw-Croux scale estimators.
    """
    n = len(data)
    if n == 0:
        return np.nan
    if n == 1:
        return 0.0
    
    h = n // 2 + 1
    k = h * (h - 1) // 2
    
    num_diffs = n * (n - 1) // 2
    diffs = np.empty(num_diffs, dtype=np.float64)
    
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            diffs[idx] = np.abs(data[i] - data[j])
            idx += 1
    
    diffs_sorted = np.sort(diffs)
    
    dn = _qn_correction_factor(n)
    
    return dn * constant * diffs_sorted[k - 1]


def sn_estimator(data: Union[pd.Series, np.ndarray], 
                 constant: float = 1.1926) -> float:
    """
    Sn (Rousseeuw-Croux) estimator - robust location-free scale measure.
    
    Sn is more efficient than MAD (58% vs 37% Gaussian efficiency) and doesn't
    require a location estimate. It's based on median of medians of pairwise differences.
    
    Sn = c * lowmed_i(med_j(|x_i - x_j|))
    
    Properties:
    - 50% breakdown point (very robust)
    - Location-free (doesn't need center estimate)
    - Better efficiency than MAD
    
    Parameters:
    -----------
    data : pd.Series or np.ndarray
        Input data (single column)
    constant : float, default=1.1926
        Scaling constant for consistency with normal distribution
    
    Returns:
    --------
    float : Sn value
    
    Examples:
    ---------
    >>> import pandas as pd
    >>> data = pd.Series([1, 2, 3, 4, 5, 100])
    >>> sn_estimator(data)
    3.5778
    
    References:
    -----------
    Rousseeuw & Croux (1993). "Alternatives to the Median Absolute Deviation"
    Journal of the American Statistical Association, 88(424), 1273-1283.
    """
    if isinstance(data, pd.Series):
        arr = data.values
    else:
        arr = np.asarray(data)
    
    if len(arr) == 0:
        return np.nan
    
    arr = arr[~np.isnan(arr)]
    
    if len(arr) == 0:
        return np.nan
    
    arr = arr.astype(np.float64)
    
    return _sn_core(arr, constant)


def qn_estimator(data: Union[pd.Series, np.ndarray], 
                 constant: float = 2.2191) -> float:
    """
    Qn (Rousseeuw-Croux) estimator - robust location-free scale measure.
    
    Qn is the most efficient of the three estimators (82% Gaussian efficiency)
    and is based on the first quartile of pairwise differences.
    
    Qn = c * {|x_i - x_j| : i < j}_(k)
    
    Properties:
    - 50% breakdown point (very robust)
    - Location-free (doesn't need center estimate)
    - Highest efficiency among robust estimators (82%)
    
    Parameters:
    -----------
    data : pd.Series or np.ndarray
        Input data (single column)
    constant : float, default=2.2191
        Scaling constant for consistency with normal distribution
    
    Returns:
    --------
    float : Qn value
    
    Examples:
    ---------
    >>> import pandas as pd
    >>> data = pd.Series([1, 2, 3, 4, 5, 100])
    >>> qn_estimator(data)
    4.4382
    
    References:
    -----------
    Rousseeuw & Croux (1993). "Alternatives to the Median Absolute Deviation"
    Journal of the American Statistical Association, 88(424), 1273-1283.
    """
    if isinstance(data, pd.Series):
        arr = data.values
    else:
        arr = np.asarray(data)
    
    if len(arr) == 0:
        return np.nan
    
    arr = arr[~np.isnan(arr)]
    
    if len(arr) == 0:
        return np.nan
    
    arr = arr.astype(np.float64)
    arr = np.sort(arr)
    
    return _qn_core(arr, constant)


@njit(cache=True, fastmath=True, parallel=True)
def _hampel_core_mad(data: np.ndarray, window_size: int, n_sigmas: float, 
                     constant: float, epsilon: float) -> np.ndarray:
    """
    Core Hampel identifier implementation with MAD scale estimator.
    
    Parameters:
    -----------
    data : np.ndarray
        Input data array
    window_size : int
        Size of moving window (must be odd)
    n_sigmas : float
        Number of standard deviations for threshold
    constant : float
        MAD scaling constant
    epsilon : float
        Minimum threshold for zero-scale windows to prevent spurious outliers
    
    Returns:
    --------
    np.ndarray : Boolean array where True indicates outlier
    """
    n = len(data)
    outliers = np.zeros(n, dtype=np.bool_)
    half_window = window_size // 2
    
    for i in prange(n):
        start_idx = max(0, i - half_window)
        end_idx = min(n, i + half_window + 1)
        
        window = data[start_idx:end_idx]
        window_clean = window[~np.isnan(window)]
        
        if len(window_clean) == 0:
            continue
        
        median = np.median(window_clean)
        scale = _mad_core(window_clean, median, constant)
        
        if scale < epsilon:
            threshold = epsilon
        else:
            threshold = n_sigmas * scale
        
        if not np.isnan(data[i]):
            if np.abs(data[i] - median) > threshold:
                outliers[i] = True
    
    return outliers


@njit(cache=True, fastmath=True, parallel=True)
def _hampel_core_sn(data: np.ndarray, window_size: int, n_sigmas: float, 
                    constant: float, epsilon: float) -> np.ndarray:
    """
    Core Hampel identifier implementation with Sn scale estimator.
    """
    n = len(data)
    outliers = np.zeros(n, dtype=np.bool_)
    half_window = window_size // 2
    
    for i in prange(n):
        start_idx = max(0, i - half_window)
        end_idx = min(n, i + half_window + 1)
        
        window = data[start_idx:end_idx]
        window_clean = window[~np.isnan(window)]
        
        if len(window_clean) == 0:
            continue
        
        median = np.median(window_clean)
        scale = _sn_core(window_clean, constant)
        
        if scale < epsilon:
            threshold = epsilon
        else:
            threshold = n_sigmas * scale
        
        if not np.isnan(data[i]):
            if np.abs(data[i] - median) > threshold:
                outliers[i] = True
    
    return outliers


@njit(cache=True, fastmath=True, parallel=True)
def _hampel_core_qn(data: np.ndarray, window_size: int, n_sigmas: float, 
                    constant: float, epsilon: float) -> np.ndarray:
    """
    Core Hampel identifier implementation with Qn scale estimator.
    """
    n = len(data)
    outliers = np.zeros(n, dtype=np.bool_)
    half_window = window_size // 2
    
    for i in prange(n):
        start_idx = max(0, i - half_window)
        end_idx = min(n, i + half_window + 1)
        
        window = data[start_idx:end_idx]
        window_clean = window[~np.isnan(window)]
        
        if len(window_clean) == 0:
            continue
        
        window_sorted = np.sort(window_clean)
        median = np.median(window_clean)
        scale = _qn_core(window_sorted, constant)
        
        if scale < epsilon:
            threshold = epsilon
        else:
            threshold = n_sigmas * scale
        
        if not np.isnan(data[i]):
            if np.abs(data[i] - median) > threshold:
                outliers[i] = True
    
    return outliers


def hampel_identifier(data: Union[pd.Series, np.ndarray],
                      window_size: int = 7,
                      n_sigmas: float = 3.0,
                      scale_estimator: str = 'mad',
                      constant: float = None,
                      epsilon: float = 1e-10,
                      return_outliers: bool = True) -> Union[pd.Series, np.ndarray]:
    """
    Hampel identifier for outlier detection using robust scale estimators.
    
    For each point, compute a robust scale estimate in a centered window around it.
    Flag as outlier if |x_i - median_window| > n_sigmas * scale_window.
    
    This is a robust alternative to z-score based outlier detection.
    
    Parameters:
    -----------
    data : pd.Series or np.ndarray
        Input data (single column). Data should be numeric (int or float).
        Object dtypes will be converted and may produce unexpected results.
    window_size : int, default=7
        Size of moving window. Will be adjusted to odd number if even
        (incremented by 1) to ensure symmetric windows.
    n_sigmas : float, default=3.0
        Number of scale-based "standard deviations" for outlier threshold
    scale_estimator : str, default='mad'
        Robust scale estimator to use: 'mad', 'sn', or 'qn'
        - 'mad': Median Absolute Deviation (37% efficiency)
        - 'sn': Rousseeuw-Croux Sn (58% efficiency)
        - 'qn': Rousseeuw-Croux Qn (82% efficiency)
    constant : float, optional
        Scaling constant for consistency with normal distribution
        If None, uses default for chosen estimator:
        - MAD: 1.4826
        - Sn: 1.1926
        - Qn: 2.2191
    epsilon : float, default=1e-10
        Minimum threshold for zero-scale windows to prevent spurious outliers
        in near-constant data regions
    return_outliers : bool, default=True
        If True, return boolean mask of outliers
        If False, return cleaned data (outliers set to NaN)
    
    Returns:
    --------
    pd.Series or np.ndarray : 
        If return_outliers=True: Boolean mask where True indicates outlier
        If return_outliers=False: Data with outliers replaced by NaN
        Return type matches input type.
    
    Examples:
    ---------
    >>> import pandas as pd
    >>> data = pd.Series([1, 2, 3, 4, 5, 100, 6, 7, 8])
    >>> hampel_identifier(data, window_size=5)
    0    False
    1    False
    2    False
    3    False
    4    False
    5     True
    6    False
    7    False
    8    False
    dtype: bool
    
    >>> hampel_identifier(data, window_size=5, return_outliers=False)
    0     1.0
    1     2.0
    2     3.0
    3     4.0
    4     5.0
    5     NaN
    6     6.0
    7     7.0
    8     8.0
    dtype: float64
    """
    is_series = isinstance(data, pd.Series)
    
    if is_series:
        arr = data.values.astype(np.float64)
        index = data.index
    else:
        arr = np.asarray(data, dtype=np.float64)
    
    if len(arr) == 0:
        if return_outliers:
            return pd.Series([], dtype=bool) if is_series else np.array([], dtype=bool)
        else:
            return pd.Series([], dtype=float) if is_series else np.array([], dtype=float)
    
    if window_size % 2 == 0:
        window_size += 1
    
    if window_size < 3:
        window_size = 3
    
    scale_estimator = scale_estimator.lower()
    if scale_estimator not in ['mad', 'sn', 'qn']:
        raise ValueError(f"scale_estimator must be 'mad', 'sn', or 'qn', got '{scale_estimator}'")
    
    if constant is None:
        if scale_estimator == 'mad':
            constant = 1.4826
        elif scale_estimator == 'sn':
            constant = 1.1926
        elif scale_estimator == 'qn':
            constant = 2.2191
    
    if scale_estimator == 'mad':
        outliers = _hampel_core_mad(arr, window_size, n_sigmas, constant, epsilon)
    elif scale_estimator == 'sn':
        outliers = _hampel_core_sn(arr, window_size, n_sigmas, constant, epsilon)
    else:
        outliers = _hampel_core_qn(arr, window_size, n_sigmas, constant, epsilon)
    
    if return_outliers:
        if is_series:
            return pd.Series(outliers, index=index)
        else:
            return outliers
    else:
        cleaned = arr.copy()
        cleaned[outliers] = np.nan
        if is_series:
            return pd.Series(cleaned, index=index)
        else:
            return cleaned


def harrell_davis_quantile(data: Union[pd.Series, np.ndarray], 
                           p: float = 0.5) -> float:
    """
    Harrell-Davis quantile estimator - a more robust quantile estimation method.
    
    The Harrell-Davis estimator uses weighted averages based on the incomplete beta 
    function, providing more robust estimates than the straightforward sample quantile,
    especially for bimodal and multimodal distributions.
    
    The pth quantile is estimated as:
    Q_p = Σ W_{n,i} * X_{(i)}
    
    where weights W_{n,i} come from the regularized incomplete beta function:
    W_{n,i} = I_{i/n}(α, β) - I_{(i-1)/n}(α, β)
    with α = p(n+1), β = (1-p)(n+1)
    
    Parameters:
    -----------
    data : pd.Series or np.ndarray
        Input data array (will be sorted internally)
    p : float, default=0.5
        Quantile probability (0 < p < 1). Default 0.5 returns the median.
    
    Returns:
    --------
    float : Harrell-Davis quantile estimate
    
    Examples:
    ---------
    >>> import numpy as np
    >>> data = np.array([4, 10, 15, 18, 19, 20, 501, 502, 503, 504, 3000])
    >>> harrell_davis_quantile(data, 0.5)  # HD median
    202.0452  # More robust than straightforward median (20)
    
    >>> harrell_davis_quantile(data, 0.25)  # First quartile
    >>> harrell_davis_quantile(data, 0.75)  # Third quartile
    
    References:
    -----------
    Harrell, F.E. & Davis, C.E. (1982). "A new distribution-free quantile estimator"
    Biometrika, 69(3), 635-640.
    
    Akinshin, A. (2020). "DoubleMAD outlier detector based on Harrell-Davis quantile estimator"
    https://aakinshin.net/posts/harrell-davis-double-mad-outlier-detector/
    """
    if isinstance(data, pd.Series):
        arr = data.values
    else:
        arr = np.asarray(data)
    
    arr = arr[~np.isnan(arr)]
    
    if len(arr) == 0:
        return np.nan
    if len(arr) == 1:
        return float(arr[0])
    
    arr = np.sort(arr).astype(np.float64)
    n = len(arr)
    
    alpha = p * (n + 1)
    beta = (1 - p) * (n + 1)
    
    weights = np.zeros(n)
    for i in range(n):
        upper = special.betainc(alpha, beta, (i + 1) / n)
        lower = special.betainc(alpha, beta, i / n)
        weights[i] = upper - lower
    
    return np.sum(weights * arr)


def double_mad(data: Union[pd.Series, np.ndarray],
               constant: float = 1.4826,
               use_harrell_davis: bool = True) -> Tuple[float, float, float]:
    """
    Double Median Absolute Deviation - asymmetric robust scale estimator.
    
    Instead of using a single MAD for both sides of the distribution,
    Double MAD computes separate MAD values for values below and above the median.
    This is particularly useful for skewed distributions where lower and upper
    outlier thresholds should differ.
    
    MAD_lower = C * median(|x_i - M|) for x_i <= M
    MAD_upper = C * median(|x_i - M|) for x_i >= M
    
    Parameters:
    -----------
    data : pd.Series or np.ndarray
        Input data array
    constant : float, default=1.4826
        Scaling constant for consistency with normal distribution
    use_harrell_davis : bool, default=True
        If True, use Harrell-Davis quantile estimator for median calculation
        (more robust for bimodal distributions)
        If False, use standard median
    
    Returns:
    --------
    tuple : (median, mad_lower, mad_upper)
        - median: The center value (HD or standard median)
        - mad_lower: MAD for values <= median
        - mad_upper: MAD for values >= median
    
    Examples:
    ---------
    >>> import numpy as np
    >>> # Right-skewed data with obvious outliers at 2000, 2001, 2002
    >>> data = np.array([100, 101, 102, 103, 110, 111, 112, 120, 121, 122, 
    ...                  140, 160, 180, 200, 220, 240, 2000, 2001, 2002])
    >>> median, mad_l, mad_u = double_mad(data)
    >>> print(f"Median: {median:.2f}, MAD_lower: {mad_l:.2f}, MAD_upper: {mad_u:.2f}")
    
    References:
    -----------
    Rosenmai, P. "Using the Median Absolute Deviation to Find Outliers"
    https://eurekastatistics.com/using-the-median-absolute-deviation-to-find-outliers/
    
    Akinshin, A. (2020). "DoubleMAD outlier detector based on Harrell-Davis quantile estimator"
    """
    if isinstance(data, pd.Series):
        arr = data.values
    else:
        arr = np.asarray(data)
    
    arr = arr[~np.isnan(arr)]
    
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    if len(arr) == 1:
        return float(arr[0]), 0.0, 0.0
    
    arr = arr.astype(np.float64)
    
    if use_harrell_davis:
        median = harrell_davis_quantile(arr, 0.5)
    else:
        median = np.median(arr)
    
    lower_values = arr[arr <= median]
    upper_values = arr[arr >= median]
    
    if len(lower_values) > 0:
        lower_deviations = np.abs(lower_values - median)
        if use_harrell_davis:
            mad_lower = constant * harrell_davis_quantile(lower_deviations, 0.5)
        else:
            mad_lower = constant * np.median(lower_deviations)
    else:
        mad_lower = 0.0
    
    if len(upper_values) > 0:
        upper_deviations = np.abs(upper_values - median)
        if use_harrell_davis:
            mad_upper = constant * harrell_davis_quantile(upper_deviations, 0.5)
        else:
            mad_upper = constant * np.median(upper_deviations)
    else:
        mad_upper = 0.0
    
    return median, mad_lower, mad_upper


def double_mad_outlier_detector(data: Union[pd.Series, np.ndarray],
                                 k: float = 3.0,
                                 constant: float = 1.4826,
                                 use_harrell_davis: bool = True,
                                 return_thresholds: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """
    Double MAD outlier detector based on the Harrell-Davis quantile estimator.
    
    This is a robust outlier detection algorithm that works well with:
    - Non-normal distributions (heavy-tailed, skewed)
    - Asymmetric distributions (right-skewed, left-skewed)
    - Bimodal distributions
    
    The algorithm uses asymmetric thresholds:
    - Lower threshold = Median - k * MAD_lower
    - Upper threshold = Median + k * MAD_upper
    
    Combined with the Harrell-Davis quantile estimator for more robust median 
    estimation, this approach correctly identifies outliers in challenging 
    distributions where simpler methods fail.
    
    Parameters:
    -----------
    data : pd.Series or np.ndarray
        Input data array
    k : float, default=3.0
        Scale factor for outlier thresholds (similar to number of standard deviations)
    constant : float, default=1.4826
        Scaling constant for MAD (for consistency with normal distribution)
    use_harrell_davis : bool, default=True
        If True, use Harrell-Davis quantile estimator (recommended for robustness)
        If False, use standard median
    return_thresholds : bool, default=False
        If True, also return a dict with median, mad_lower, mad_upper, 
        lower_threshold, upper_threshold
    
    Returns:
    --------
    np.ndarray or tuple:
        Boolean array where True indicates an outlier.
        If return_thresholds=True, returns (outliers, thresholds_dict)
    
    Examples:
    ---------
    >>> import numpy as np
    >>> # Right-skewed distribution with outliers
    >>> data = np.array([100, 101, 102, 103, 110, 111, 112, 120, 121, 122,
    ...                  140, 160, 180, 200, 220, 240, 2000, 2001, 2002])
    >>> outliers = double_mad_outlier_detector(data)
    >>> print(f"Outliers: {data[outliers]}")  # [2000, 2001, 2002]
    
    >>> # With thresholds
    >>> outliers, thresholds = double_mad_outlier_detector(data, return_thresholds=True)
    >>> print(f"Lower: {thresholds['lower']:.2f}, Upper: {thresholds['upper']:.2f}")
    
    >>> # Bimodal distribution with single outlier
    >>> data = np.array([4, 10, 15, 18, 19, 20, 501, 502, 503, 504, 3000])
    >>> outliers = double_mad_outlier_detector(data)
    >>> print(f"Outliers: {data[outliers]}")  # [3000]
    
    Comparison with other methods:
    ------------------------------
    For the bimodal example [4, 10, 15, 18, 19, 20, 501, 502, 503, 504, 3000]:
    
    - Standard MAD: Marks 501, 502, 503, 504, 3000 as outliers (wrong!)
    - Double MAD (simple): Marks 4 and 3000 as outliers (4 is incorrect)
    - Double MAD + Harrell-Davis: Marks only 3000 as outlier (correct!)
    
    References:
    -----------
    Akinshin, A. (2020). "DoubleMAD outlier detector based on Harrell-Davis quantile estimator"
    https://aakinshin.net/posts/harrell-davis-double-mad-outlier-detector/
    
    Harrell, F.E. & Davis, C.E. (1982). "A new distribution-free quantile estimator"
    Biometrika, 69(3), 635-640.
    
    Leys, C., Ley, C., Klein, O., Bernard, P., & Licata, L. (2013).
    "Detecting outliers: Do not use standard deviation around the mean, 
    use absolute deviation around the median"
    Journal of Experimental Social Psychology, 49(4), 764-766.
    """
    if isinstance(data, pd.Series):
        arr = data.values
        is_series = True
        index = data.index
    else:
        arr = np.asarray(data)
        is_series = False
    
    original_shape = arr.shape
    arr_clean = arr[~np.isnan(arr)]
    
    if len(arr_clean) == 0:
        outliers = np.zeros(original_shape, dtype=bool)
        if return_thresholds:
            return outliers, {
                'median': np.nan, 
                'mad_lower': np.nan, 
                'mad_upper': np.nan,
                'lower': np.nan, 
                'upper': np.nan
            }
        return outliers
    
    median, mad_lower, mad_upper = double_mad(arr_clean, constant, use_harrell_davis)
    
    lower_threshold = median - k * mad_lower
    upper_threshold = median + k * mad_upper
    
    outliers = np.zeros(original_shape, dtype=bool)
    
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            if arr[i] < lower_threshold or arr[i] > upper_threshold:
                outliers[i] = True
    
    if is_series:
        outliers = pd.Series(outliers, index=index)
    
    if return_thresholds:
        thresholds = {
            'median': median,
            'mad_lower': mad_lower,
            'mad_upper': mad_upper,
            'lower': lower_threshold,
            'upper': upper_threshold
        }
        return outliers, thresholds
    
    return outliers


def remove_outliers(data: Union[pd.Series, np.ndarray],
                    k: float = 3.0,
                    use_harrell_davis: bool = True) -> Union[pd.Series, np.ndarray]:
    """
    Remove outliers from data using the Double MAD + Harrell-Davis method.
    
    Convenience function that returns the data with outliers removed (not replaced with NaN).
    
    Parameters:
    -----------
    data : pd.Series or np.ndarray
        Input data array
    k : float, default=3.0
        Scale factor for outlier thresholds
    use_harrell_davis : bool, default=True
        If True, use Harrell-Davis quantile estimator
    
    Returns:
    --------
    pd.Series or np.ndarray : Data with outliers removed
    
    Examples:
    ---------
    >>> data = np.array([1, 2, 3, 4, 5, 100, 101, 102])
    >>> clean = remove_outliers(data)
    """
    if isinstance(data, pd.Series):
        arr = data.values
        is_series = True
    else:
        arr = np.asarray(data)
        is_series = False
    
    outliers = double_mad_outlier_detector(arr, k=k, use_harrell_davis=use_harrell_davis)
    
    if is_series:
        return data[~outliers]
    else:
        return arr[~outliers]
