"""Utility for fitting multiple statistical distributions using SciPy.

This module provides a :class:`DistributionFitter` that consumes a numeric
sequence and fits a curated list of probability distributions with
``scipy.stats``. For every distribution we expose the fitted parameters, the
Anderson–Darling (AD) statistic computed via ``anderson_ksamp`` and the
associated p-value. Results are returned as structured dataclasses to
facilitate downstream reporting (e.g. conversion to pandas ``DataFrame``).

A helper :func:`plot_weibull_probability` is also available to visualise the
Weibull fit on a probability plot using Matplotlib.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

try:  # Optional runtime dependency
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover - pandas is optional
    pd = None  # type: ignore

ArrayLike = Sequence[float] | Iterable[float] | np.ndarray
ParamFormatter = Callable[[Tuple[float, ...]], Dict[str, float]]


@dataclass(frozen=True)
class DistributionConfig:
    """Configuration describing how to fit and report a distribution."""

    key: str
    display_name: str
    distribution: stats.rv_continuous
    param_formatter: ParamFormatter
    fit_kwargs: Mapping[str, Any] | None = None
    synthetic_sample_multiplier: float = 5.0
    min_synthetic_sample_size: int = 500


@dataclass
class FitResult:
    """Container holding the formatted result of a fitted distribution."""

    distribution: str
    parameters: Dict[str, float]
    ad_statistic: float
    p_value: float
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, float | str]:
        """Return the result as a flattened dictionary."""

        flattened: Dict[str, float | str] = {"distribution": self.distribution}
        flattened.update(self.parameters)
        flattened["ad_statistic"] = self.ad_statistic
        flattened["p_value"] = self.p_value
        if self.error is not None:
            flattened["error"] = self.error
        return flattened


def _ordered_formatter(names: Sequence[str], order: Optional[Sequence[int]] = None) -> ParamFormatter:
    """Create a formatter that maps fitted parameters onto named fields."""

    def formatter(params: Tuple[float, ...]) -> Dict[str, float]:
        if order is None:
            if len(names) != len(params):
                raise ValueError(
                    "Parameter count does not match names: "
                    f"expected {len(names)}, received {len(params)}"
                )
            values = params
        else:
            if len(names) != len(order):
                raise ValueError(
                    "Number of parameter names must match the explicit order provided."
                )
            values = [params[i] for i in order]
        return {name: float(value) for name, value in zip(names, values)}

    return formatter


DEFAULT_DISTRIBUTIONS: Tuple[DistributionConfig, ...] = (
    DistributionConfig(
        key="normal",
        display_name="正态分布",
        distribution=stats.norm,
        param_formatter=_ordered_formatter(["mean", "std"]),
    ),
    DistributionConfig(
        key="lognormal",
        display_name="对数正态分布",
        distribution=stats.lognorm,
        param_formatter=_ordered_formatter(["shape", "scale", "location"], order=[0, 2, 1]),
        fit_kwargs={"floc": 0.0},
    ),
    DistributionConfig(
        key="lognormal_3p",
        display_name="三参数对数正态分布",
        distribution=stats.lognorm,
        param_formatter=_ordered_formatter(["shape", "scale", "location"], order=[0, 2, 1]),
    ),
    DistributionConfig(
        key="exponential",
        display_name="指数分布",
        distribution=stats.expon,
        param_formatter=_ordered_formatter(["scale"], order=[1]),
        fit_kwargs={"floc": 0.0},
    ),
    DistributionConfig(
        key="exponential_2p",
        display_name="二参数指数分布",
        distribution=stats.expon,
        param_formatter=_ordered_formatter(["scale", "location"], order=[1, 0]),
    ),
    DistributionConfig(
        key="weibull",
        display_name="Weibull分布",
        distribution=stats.weibull_min,
        param_formatter=_ordered_formatter(["shape", "scale"], order=[0, 2]),
        fit_kwargs={"floc": 0.0},
    ),
    DistributionConfig(
        key="weibull_3p",
        display_name="三参数Weibull分布",
        distribution=stats.weibull_min,
        param_formatter=_ordered_formatter(["shape", "scale", "threshold"], order=[0, 2, 1]),
    ),
    DistributionConfig(
        key="gumbel_min",
        display_name="最小极值分布",
        distribution=stats.gumbel_l,
        param_formatter=_ordered_formatter(["location", "scale"]),
    ),
    DistributionConfig(
        key="gumbel_max",
        display_name="最大极值分布",
        distribution=stats.gumbel_r,
        param_formatter=_ordered_formatter(["location", "scale"]),
    ),
    DistributionConfig(
        key="gamma",
        display_name="Gamma分布",
        distribution=stats.gamma,
        param_formatter=_ordered_formatter(["shape", "scale"], order=[0, 2]),
        fit_kwargs={"floc": 0.0},
    ),
    DistributionConfig(
        key="gamma_3p",
        display_name="三参数Gamma分布",
        distribution=stats.gamma,
        param_formatter=_ordered_formatter(["shape", "scale", "location"], order=[0, 2, 1]),
    ),
    DistributionConfig(
        key="logistic",
        display_name="Logistic分布",
        distribution=stats.logistic,
        param_formatter=_ordered_formatter(["location", "scale"]),
    ),
    DistributionConfig(
        key="loglogistic",
        display_name="对数Logistic分布",
        distribution=stats.fisk,
        param_formatter=_ordered_formatter(["shape", "scale", "location"], order=[0, 2, 1]),
        fit_kwargs={"floc": 0.0},
    ),
    DistributionConfig(
        key="loglogistic_3p",
        display_name="三参数对数Logistic分布",
        distribution=stats.fisk,
        param_formatter=_ordered_formatter(["shape", "scale", "location"], order=[0, 2, 1]),
    ),
)


class DistributionFitter:
    """Fit a collection of SciPy distributions to numeric data."""

    def __init__(self, configs: Optional[Sequence[DistributionConfig]] = None):
        self.configs: Tuple[DistributionConfig, ...] = (
            tuple(configs) if configs is not None else DEFAULT_DISTRIBUTIONS
        )

    def fit(
        self,
        data: ArrayLike,
        *,
        random_state: Optional[int] = None,
        synthetic_sample_multiplier: Optional[float] = None,
    ) -> List[FitResult]:
        """Fit all configured distributions and collect the results."""

        clean_data = self._prepare_data(data)
        if clean_data.size < 5:
            raise ValueError("At least 5 observations are required for fitting.")

        generator = np.random.default_rng(random_state)
        results: List[FitResult] = []
        for config in self.configs:
            try:
                params = config.distribution.fit(
                    clean_data, **(config.fit_kwargs or {})
                )
                ad_stat, p_value = self._anderson_darling(
                    clean_data,
                    config,
                    params,
                    generator,
                    synthetic_sample_multiplier,
                )
                formatted_params = config.param_formatter(params)
                results.append(
                    FitResult(
                        distribution=config.display_name,
                        parameters=formatted_params,
                        ad_statistic=float(ad_stat),
                        p_value=float(p_value),
                    )
                )
            except Exception as exc:
                results.append(
                    FitResult(
                        distribution=config.display_name,
                        parameters={},
                        ad_statistic=float("nan"),
                        p_value=float("nan"),
                        error=str(exc),
                    )
                )
        return results

    @staticmethod
    def _prepare_data(data: ArrayLike) -> np.ndarray:
        try:
            array = np.asarray(data, dtype=float)
        except (TypeError, ValueError):
            array = np.asarray(list(data), dtype=float)
        if array.ndim != 1:
            raise ValueError("Input data must be one-dimensional.")
        finite_mask = np.isfinite(array)
        array = array[finite_mask]
        if array.size == 0:
            raise ValueError("Input data contains no finite observations.")
        return array

    @staticmethod
    def _anderson_darling(
        data: np.ndarray,
        config: DistributionConfig,
        params: Tuple[float, ...],
        rng: np.random.Generator,
        override_multiplier: Optional[float],
    ) -> Tuple[float, float]:
        multiplier = (
            override_multiplier
            if override_multiplier is not None
            else config.synthetic_sample_multiplier
        )
        if multiplier <= 0:
            raise ValueError("synthetic_sample_multiplier must be positive.")
        synthetic_size = max(
            int(len(data) * multiplier), config.min_synthetic_sample_size
        )
        simulated = config.distribution.rvs(
            *params,
            size=synthetic_size,
            random_state=rng,
        )
        result = stats.anderson_ksamp((data, simulated))
        significance = float(result.significance_level)
        p_value = significance if significance <= 1 else significance / 100.0
        return float(result.statistic), p_value

    def fit_as_dataframe(
        self,
        data: ArrayLike,
        **kwargs: Any,
    ) -> "pd.DataFrame":  # type: ignore[name-defined]
        """Convenience wrapper returning the fit results as a DataFrame."""

        if pd is None:  # pragma: no cover - optional dependency guard
            raise ImportError(
                "pandas is required for fit_as_dataframe(). Install pandas to continue."
            )
        results = self.fit(data, **kwargs)
        rows = [result.as_dict() for result in results]
        return pd.DataFrame(rows)


def plot_weibull_probability(
    data: ArrayLike,
    *,
    ax: Any = None,
) -> Any:
    """Plot a Weibull probability plot for the provided data."""

    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency guard
        raise ImportError(
            "matplotlib is required for plot_weibull_probability()."
        ) from exc

    clean_data = DistributionFitter._prepare_data(data)
    if clean_data.size < 3:
        raise ValueError("At least 3 observations are required for a probability plot.")

    shape, loc, scale = stats.weibull_min.fit(clean_data, floc=0)
    sorted_data = np.sort(clean_data)
    n = len(sorted_data)
    plotting_positions = (np.arange(1, n + 1) - 0.3) / (n + 0.4)
    theoretical_quantiles = stats.weibull_min.ppf(
        plotting_positions, shape, loc=loc, scale=scale
    )

    ax = ax or plt.subplots()[1]
    ax.scatter(theoretical_quantiles, sorted_data, alpha=0.75, label="Observed data")
    ref_line = np.linspace(theoretical_quantiles.min(), theoretical_quantiles.max(), 100)
    ax.plot(ref_line, ref_line, "r--", label="Ideal fit")
    ax.set_title("Weibull Probability Plot")
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Observed data")
    ax.legend()
    return ax


__all__ = [
    "DistributionConfig",
    "DistributionFitter",
    "FitResult",
    "DEFAULT_DISTRIBUTIONS",
    "plot_weibull_probability",
]
