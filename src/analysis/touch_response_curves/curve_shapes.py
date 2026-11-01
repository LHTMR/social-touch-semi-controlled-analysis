"""Registry of the six candidate curve shapes and how to fit them to x and y.

Shapes follow the plan's Definitions, with x standardised inside the fit and the
parameters reported in raw units:

- flat: ``a``
- linear: ``a + b*x``
- logarithmic: ``a + b*ln(x)``
- quadratic: ``a + b*x + c*x**2``
- exponential: ``a + b*exp(c*x)``, levelling off for ``c < 0``, speeding up for ``c > 0``
- sigmoid: ``L + (U - L) / (1 + exp(-(x - x0) / s))``

The registry order is simplest first: fewer parameters first, and among equals the
one whose fitted line is easiest to read.

This module knows x and y only. It must not know about outcomes, neurons, splits or
column names. A nonlinear fit that fails is a result (``did_not_converge``), while
corrupt input raises.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

# Below this |c*z| the exponential basis switches to its Taylor series, because
# expm1(c*z)/c and its derivative lose precision as c approaches 0 (the linear limit).
_EXPONENTIAL_SERIES_LIMIT = 1e-5

# Exponential starts and limit, as total exponent change across the observed x range.
# Without a limit the least-squares optimum on noisy data often lies at infinity: c
# steepens without end to chase one extreme touch. At the limit, exp(30) = 1e13, the
# whole change already sits at that touch, so the limit removes no readable curve.
_EXPONENTIAL_START_EXPONENT_SPANS = (-4.0, -1.0, 1.0, 4.0)
_EXPONENTIAL_MAX_EXPONENT_SPAN = 30.0

# Sigmoid starts and limits, relative to the observed x range. The plateau starts are
# outcome percentiles. Without limits the optimum on near-straight data lies at infinity:
# the width grows and the plateaus run off along a ridge of equal fit. At the widest
# limit the curve is already a straight line within the data, at the narrowest a step,
# and a centre beyond the range by more than the range itself shows no transition.
_SIGMOID_START_CENTRE_PERCENTILES = (25.0, 50.0, 75.0)
_SIGMOID_START_WIDTH_SHARES_OF_RANGE = (0.05, 0.25)
_SIGMOID_START_PLATEAU_PERCENTILES = (10.0, 90.0)
_SIGMOID_WIDTH_LIMITS_AS_SHARE_OF_RANGE = (1e-3, 10.0)
_SIGMOID_CENTRE_MARGIN_AS_SHARE_OF_RANGE = 1.0


class FitStatus(str, Enum):
    """Outcome of one attempt to fit a shape."""

    CONVERGED = "converged"
    DID_NOT_CONVERGE = "did_not_converge"
    NOT_COMPUTABLE = "not_computable"


@dataclass(frozen=True)
class SolverSettings:
    """Budget and stopping rule of the nonlinear solver, supplied by the caller.

    Both tolerances are relative, so the result does not depend on the outcome's unit.
    """

    max_evaluations: int
    relative_tolerance: float

    def __post_init__(self) -> None:
        if self.max_evaluations < 1:
            raise ValueError(f"max_evaluations must be >= 1, got {self.max_evaluations}")
        if not self.relative_tolerance > 0:
            raise ValueError(
                f"relative_tolerance must be > 0, got {self.relative_tolerance}"
            )


def _identity(x: np.ndarray) -> np.ndarray:
    return x


def _natural_log_of_positive(x: np.ndarray) -> np.ndarray:
    """Return ln(x). Non-positive x must never reach this shape (plan's choice P1)."""
    if np.any(x <= 0):
        raise ValueError(
            f"Logarithmic shape received x <= 0 (minimum {np.min(x)}); "
            "the caller must exclude these touches before fitting."
        )
    return np.log(x)


def _flat_model(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return np.full(z.shape, theta[0], dtype=float)


def _flat_design(z: np.ndarray, theta: Optional[np.ndarray] = None) -> np.ndarray:
    return np.ones((z.size, 1))


def _flat_to_raw(theta: np.ndarray, center: float, scale: float) -> tuple[float, ...]:
    return (float(theta[0]),)


def _straight_line_model(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return theta[0] + theta[1] * z


def _straight_line_design(z: np.ndarray, theta: Optional[np.ndarray] = None) -> np.ndarray:
    return np.column_stack((np.ones(z.size), z))


def _straight_line_to_raw(theta: np.ndarray, center: float, scale: float) -> tuple[float, ...]:
    slope = theta[1] / scale
    return (float(theta[0] - slope * center), float(slope))


def _quadratic_model(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return theta[0] + theta[1] * z + theta[2] * z**2


def _quadratic_design(z: np.ndarray, theta: Optional[np.ndarray] = None) -> np.ndarray:
    return np.column_stack((np.ones(z.size), z, z**2))


def _quadratic_to_raw(theta: np.ndarray, center: float, scale: float) -> tuple[float, ...]:
    a0, b0, c0 = theta
    return (
        float(a0 - b0 * center / scale + c0 * center**2 / scale**2),
        float(b0 / scale - 2.0 * c0 * center / scale**2),
        float(c0 / scale**2),
    )


def _exponential_basis(z: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(exp(c*z) - 1)/c`` and its derivative with respect to c.

    Writing the exponential as ``A + B*(exp(c*z) - 1)/c`` keeps the fit well
    conditioned when the data are close to a straight line: c can approach 0 without
    A and B running off to infinity, which ``a + b*exp(c*x)`` would require.
    """
    exponent = c * z
    is_small = np.abs(exponent) < _EXPONENTIAL_SERIES_LIMIT
    safe_c = c if c != 0.0 else 1.0
    with np.errstate(over="ignore", invalid="ignore"):
        basis = np.where(
            is_small,
            z * (1.0 + exponent / 2.0 + exponent**2 / 6.0),
            np.expm1(exponent) / safe_c,
        )
        derivative = np.where(
            is_small,
            z**2 * (0.5 + exponent / 6.0 + exponent**2 / 24.0),
            (exponent * np.exp(exponent) - np.expm1(exponent)) / safe_c**2,
        )
    return basis, derivative


def _exponential_model(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    basis, _ = _exponential_basis(z, theta[2])
    return theta[0] + theta[1] * basis


def _exponential_jacobian(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    basis, derivative = _exponential_basis(z, theta[2])
    return np.column_stack((np.ones(z.size), basis, theta[1] * derivative))


def _exponential_starts(z: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """One start per exponent span, with A and B solved in closed form for that c."""
    z_span = np.ptp(z)
    starts = []
    for exponent_span in _EXPONENTIAL_START_EXPONENT_SPANS:
        c = exponent_span / z_span
        basis, _ = _exponential_basis(z, c)
        design = np.column_stack((np.ones(z.size), basis))
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        starts.append(np.array([coefficients[0], coefficients[1], c]))
    return starts


def _exponential_bounds(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c_limit = _EXPONENTIAL_MAX_EXPONENT_SPAN / np.ptp(z)
    return np.array([-np.inf, -np.inf, -c_limit]), np.array([np.inf, np.inf, c_limit])


def _exponential_to_raw(theta: np.ndarray, center: float, scale: float) -> tuple[float, ...]:
    a0, b0, c0 = theta
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        amplitude = np.divide(b0, c0)
        return (
            float(a0 - amplitude),
            float(amplitude * np.exp(-c0 * center / scale)),
            float(c0 / scale),
        )


def _sigmoid_model(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    lower, upper, centre, log_width = theta
    return lower + (upper - lower) * expit((z - centre) / np.exp(log_width))


def _sigmoid_jacobian(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    lower, upper, centre, log_width = theta
    width = np.exp(log_width)
    scaled = (z - centre) / width
    step = expit(scaled)
    slope = (upper - lower) * step * (1.0 - step)
    return np.column_stack((1.0 - step, step, -slope / width, -slope * scaled))


def _sigmoid_starts(z: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """Rising and falling starts across several centres and widths."""
    low, high = np.percentile(y, _SIGMOID_START_PLATEAU_PERCENTILES)
    centres = np.percentile(z, _SIGMOID_START_CENTRE_PERCENTILES)
    z_span = np.ptp(z)
    return [
        np.array([first, second, centre, np.log(width_share * z_span)])
        for first, second in ((low, high), (high, low))
        for centre in centres
        for width_share in _SIGMOID_START_WIDTH_SHARES_OF_RANGE
    ]


def _sigmoid_bounds(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z_span = np.ptp(z)
    margin = _SIGMOID_CENTRE_MARGIN_AS_SHARE_OF_RANGE * z_span
    narrowest, widest = _SIGMOID_WIDTH_LIMITS_AS_SHARE_OF_RANGE
    return (
        np.array([-np.inf, -np.inf, z.min() - margin, np.log(narrowest * z_span)]),
        np.array([np.inf, np.inf, z.max() + margin, np.log(widest * z_span)]),
    )


def _sigmoid_to_raw(theta: np.ndarray, center: float, scale: float) -> tuple[float, ...]:
    lower, upper, centre, log_width = theta
    return (
        float(lower),
        float(upper),
        float(center + scale * centre),
        float(scale * np.exp(log_width)),
    )


def _flat_raw(x: np.ndarray, a: float) -> np.ndarray:
    return np.full(x.shape, a, dtype=float)


def _linear_raw(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return a + b * x


def _logarithmic_raw(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return a + b * _natural_log_of_positive(x)


def _quadratic_raw(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a + b * x + c * x**2


def _exponential_raw(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a + b * np.exp(c * x)


def _sigmoid_raw(x: np.ndarray, L: float, U: float, x0: float, s: float) -> np.ndarray:
    return L + (U - L) * expit((x - x0) / s)


@dataclass(frozen=True, eq=False)
class CurveShape:
    """One candidate shape.

    ``model`` and ``jacobian`` work in the fit's standardised coordinate. A shape with
    ``start_values=None`` is linear in its parameters: its ``jacobian`` is the design
    matrix and it is solved in closed form. Otherwise ``parameter_bounds`` gives the
    limits of the nonlinear search, from the standardised x of all touches.
    """

    name: str
    parameter_names: tuple[str, ...]
    minimum_distinct_x: int
    uses_x: bool
    x_transform: Callable[[np.ndarray], np.ndarray]
    model: Callable[[np.ndarray, np.ndarray], np.ndarray]
    jacobian: Callable[[np.ndarray, np.ndarray], np.ndarray]
    start_values: Optional[Callable[[np.ndarray, np.ndarray], list[np.ndarray]]]
    parameter_bounds: Optional[Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]]
    to_raw_parameters: Callable[[np.ndarray, float, float], tuple[float, ...]]
    raw_function: Callable[..., np.ndarray]

    @property
    def n_parameters(self) -> int:
        return len(self.parameter_names)


FLAT_SHAPE_NAME = "flat"
SIGMOID_SHAPE_NAME = "sigmoid"

CURVE_SHAPES: tuple[CurveShape, ...] = (
    CurveShape(
        name=FLAT_SHAPE_NAME,
        parameter_names=("a",),
        minimum_distinct_x=1,
        uses_x=False,
        x_transform=_identity,
        model=_flat_model,
        jacobian=_flat_design,
        start_values=None,
        parameter_bounds=None,
        to_raw_parameters=_flat_to_raw,
        raw_function=_flat_raw,
    ),
    CurveShape(
        name="linear",
        parameter_names=("a", "b"),
        minimum_distinct_x=2,
        uses_x=True,
        x_transform=_identity,
        model=_straight_line_model,
        jacobian=_straight_line_design,
        start_values=None,
        parameter_bounds=None,
        to_raw_parameters=_straight_line_to_raw,
        raw_function=_linear_raw,
    ),
    CurveShape(
        name="logarithmic",
        parameter_names=("a", "b"),
        minimum_distinct_x=2,
        uses_x=True,
        x_transform=_natural_log_of_positive,
        model=_straight_line_model,
        jacobian=_straight_line_design,
        start_values=None,
        parameter_bounds=None,
        to_raw_parameters=_straight_line_to_raw,
        raw_function=_logarithmic_raw,
    ),
    CurveShape(
        name="quadratic",
        parameter_names=("a", "b", "c"),
        minimum_distinct_x=3,
        uses_x=True,
        x_transform=_identity,
        model=_quadratic_model,
        jacobian=_quadratic_design,
        start_values=None,
        parameter_bounds=None,
        to_raw_parameters=_quadratic_to_raw,
        raw_function=_quadratic_raw,
    ),
    CurveShape(
        name="exponential",
        parameter_names=("a", "b", "c"),
        minimum_distinct_x=3,
        uses_x=True,
        x_transform=_identity,
        model=_exponential_model,
        jacobian=_exponential_jacobian,
        start_values=_exponential_starts,
        parameter_bounds=_exponential_bounds,
        to_raw_parameters=_exponential_to_raw,
        raw_function=_exponential_raw,
    ),
    CurveShape(
        name=SIGMOID_SHAPE_NAME,
        parameter_names=("L", "U", "x0", "s"),
        minimum_distinct_x=4,
        uses_x=True,
        x_transform=_identity,
        model=_sigmoid_model,
        jacobian=_sigmoid_jacobian,
        start_values=_sigmoid_starts,
        parameter_bounds=_sigmoid_bounds,
        to_raw_parameters=_sigmoid_to_raw,
        raw_function=_sigmoid_raw,
    ),
)

_SHAPE_RANK_BY_NAME = {shape.name: rank for rank, shape in enumerate(CURVE_SHAPES)}


def select_curve_shapes(names: tuple[str, ...]) -> tuple[CurveShape, ...]:
    """Return the named shapes, simplest first. An unknown or repeated name raises."""
    if len(set(names)) != len(names):
        raise ValueError(f"Repeated shape name in {names}")
    unknown = sorted(set(names) - set(_SHAPE_RANK_BY_NAME))
    if unknown:
        raise ValueError(f"Unknown shape names {unknown}; known: {list(_SHAPE_RANK_BY_NAME)}")
    return tuple(shape for shape in CURVE_SHAPES if shape.name in names)


def order_simplest_first(shapes: tuple[CurveShape, ...]) -> tuple[CurveShape, ...]:
    """Return the shapes in registry order. A shape outside the registry raises."""
    return tuple(sorted(shapes, key=lambda shape: _SHAPE_RANK_BY_NAME[shape.name]))


@dataclass(frozen=True, eq=False)
class FittedCurve:
    """A fitted shape, able to predict at any x and to report raw-unit parameters.

    Prediction uses the standardised coordinate, not the raw parameters, because
    ``a + b*exp(c*x)`` cancels large terms when c is near 0 and loses precision.
    """

    shape: CurveShape
    theta: np.ndarray
    x_center: float
    x_scale: float
    search_bounds: Optional[tuple[np.ndarray, np.ndarray]]

    def predict(self, x: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            return self.shape.model(_to_fit_coordinate(self.shape, x, self.x_center, self.x_scale), self.theta)

    def raw_parameters(self) -> dict[str, float]:
        values = self.shape.to_raw_parameters(self.theta, self.x_center, self.x_scale)
        return dict(zip(self.shape.parameter_names, values))


@dataclass(frozen=True, eq=False)
class ShapeFit:
    """Result of one fit: a curve when converged, otherwise the reason there is none."""

    shape: CurveShape
    status: FitStatus
    curve: Optional[FittedCurve]
    reason: str

    def __post_init__(self) -> None:
        if (self.status is FitStatus.CONVERGED) != (self.curve is not None):
            raise ValueError(f"Status {self.status} is inconsistent with curve {self.curve}")


def _validate_x_and_y(x: np.ndarray, y: np.ndarray) -> None:
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size == 0:
        raise ValueError(f"x and y must be equal-length, non-empty 1D; got {x.shape} and {y.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("x holds NaN or infinite values")
    if not np.all(np.isfinite(y)):
        raise ValueError("y holds NaN or infinite values")


def explain_why_not_computable(shape: CurveShape, x: np.ndarray) -> Optional[str]:
    """Return why this shape cannot be fitted on these x values, or None if it can.

    Beyond the plan's rule on touch count, a shape also needs as many distinct x
    values as parameters. Otherwise its parameters are not determined, however many
    touches share those values.
    """
    if x.size <= shape.n_parameters:
        return f"{x.size} touches is not more than {shape.n_parameters} parameters"
    n_distinct = np.unique(x).size
    if n_distinct < shape.minimum_distinct_x:
        return f"{n_distinct} distinct x values, shape needs {shape.minimum_distinct_x}"
    return None


def _to_fit_coordinate(shape: CurveShape, x: np.ndarray, center: float, scale: float) -> np.ndarray:
    if not shape.uses_x:
        return np.zeros(x.shape)
    return (shape.x_transform(x) - center) / scale


def _standardisation_of(shape: CurveShape, x: np.ndarray) -> tuple[float, float]:
    """Return centre and scale of the shape's coordinate; a flat curve ignores x."""
    if not shape.uses_x:
        return 0.0, 1.0
    transformed = shape.x_transform(x)
    return float(np.mean(transformed)), float(np.std(transformed))


def _solve_closed_form(
    shape: CurveShape, z: np.ndarray, y: np.ndarray, center: float, scale: float
) -> ShapeFit:
    design = shape.jacobian(z, None)
    theta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < shape.n_parameters:
        return ShapeFit(
            shape,
            FitStatus.DID_NOT_CONVERGE,
            None,
            f"design matrix rank {rank} below {shape.n_parameters} parameters",
        )
    return ShapeFit(shape, FitStatus.CONVERGED, FittedCurve(shape, theta, center, scale, None), "")


def _run_solver(
    shape: CurveShape,
    z: np.ndarray,
    y: np.ndarray,
    start: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    solver: SolverSettings,
) -> tuple[Optional[np.ndarray], float, str]:
    """Return ``(theta, cost, reason)``; theta is None when the solver did not converge."""

    def residuals(theta: np.ndarray) -> np.ndarray:
        return shape.model(z, theta) - y

    def jacobian(theta: np.ndarray) -> np.ndarray:
        return shape.jacobian(z, theta)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        try:
            result = least_squares(
                residuals,
                start,
                jac=jacobian,
                bounds=bounds,
                method="trf",
                x_scale="jac",
                ftol=solver.relative_tolerance,
                xtol=solver.relative_tolerance,
                gtol=None,
                max_nfev=solver.max_evaluations,
            )
        except np.linalg.LinAlgError as error:
            return None, np.inf, f"solver linear algebra failed: {error}"
    if not result.success:
        return None, np.inf, f"solver stopped without converging: {result.message}"
    return result.x, float(result.cost), ""


def fit_shape_with_multiple_starts(
    shape: CurveShape, x: np.ndarray, y: np.ndarray, solver: SolverSettings
) -> ShapeFit:
    """Fit a shape on all given touches and keep the lowest-cost converged solution.

    x is standardised here (ln(x) for the logarithmic shape, whose coordinate it is).
    Failure to converge from every start is returned as ``did_not_converge``, as is a
    solution with no finite raw-unit parameters. Corrupt input raises.
    """
    _validate_x_and_y(x, y)
    reason = explain_why_not_computable(shape, x)
    if reason is not None:
        return ShapeFit(shape, FitStatus.NOT_COMPUTABLE, None, reason)

    center, scale = _standardisation_of(shape, x)
    z = _to_fit_coordinate(shape, x, center, scale)
    if shape.start_values is None:
        fit = _solve_closed_form(shape, z, y, center, scale)
    else:
        fit = _fit_from_best_start(shape, z, y, center, scale, solver)
    if fit.curve is None:
        return fit
    if not np.all(np.isfinite(list(fit.curve.raw_parameters().values()))):
        return ShapeFit(
            shape,
            FitStatus.DID_NOT_CONVERGE,
            None,
            f"no finite raw-unit parameters: {fit.curve.raw_parameters()}",
        )
    return fit


def _fit_from_best_start(
    shape: CurveShape,
    z: np.ndarray,
    y: np.ndarray,
    center: float,
    scale: float,
    solver: SolverSettings,
) -> ShapeFit:
    bounds = shape.parameter_bounds(z)
    best_theta = None
    best_cost = np.inf
    last_reason = ""
    for start in shape.start_values(z, y):
        theta, cost, reason = _run_solver(shape, z, y, start, bounds, solver)
        if theta is None:
            last_reason = reason
        elif cost < best_cost:
            best_theta, best_cost = theta, cost
    if best_theta is None:
        return ShapeFit(shape, FitStatus.DID_NOT_CONVERGE, None, f"no start converged; {last_reason}")
    curve = FittedCurve(shape, best_theta, center, scale, bounds)
    return ShapeFit(shape, FitStatus.CONVERGED, curve, "")


def refit_shape_from_warm_start(
    all_touch_curve: FittedCurve, x: np.ndarray, y: np.ndarray, solver: SolverSettings
) -> ShapeFit:
    """Refit a shape on a subset of touches, starting from its all-touch parameters.

    The subset reuses the all-touch standardisation and search limits, so the warm start
    applies directly. No information leaks to held-out touches: every shape is closed under a
    shift and rescale of its coordinate, so the fitted curve is the same under any
    standardisation, and the standardisation only helps the solver.
    """
    _validate_x_and_y(x, y)
    shape = all_touch_curve.shape
    reason = explain_why_not_computable(shape, x)
    if reason is not None:
        return ShapeFit(shape, FitStatus.NOT_COMPUTABLE, None, reason)

    center, scale = all_touch_curve.x_center, all_touch_curve.x_scale
    z = _to_fit_coordinate(shape, x, center, scale)
    if shape.start_values is None:
        return _solve_closed_form(shape, z, y, center, scale)
    bounds = all_touch_curve.search_bounds
    theta, _, solver_reason = _run_solver(shape, z, y, all_touch_curve.theta, bounds, solver)
    if theta is None:
        return ShapeFit(shape, FitStatus.DID_NOT_CONVERGE, None, solver_reason)
    return ShapeFit(shape, FitStatus.CONVERGED, FittedCurve(shape, theta, center, scale, bounds), "")
