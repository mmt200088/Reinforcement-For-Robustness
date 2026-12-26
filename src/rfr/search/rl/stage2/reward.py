"""Stage-2 reward calculation and diagnostic breakdowns.

The production ``robust_constrained`` reward uses six bootstrap probabilities
(loss, metric1, metric2 precision and stability) and a bounded dual-resource
score, ordering precision before stability and resource savings so infeasible
candidates never receive cost credit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple

import numpy as np


DEFAULT_BASELINE_AVG_K = 13.0
DEFAULT_REWARD_DESIGN = "robust_constrained"
DEFAULT_ACC_TOLERANCE = 0.005
DEFAULT_STAB_TOLERANCE = 1.2
DEFAULT_STAB_FLOOR = 1.0e-2
DEFAULT_MARGIN_DENOM_FLOOR = 0.01
DEFAULT_S = 1.0


@dataclass
class BaselineCostStats:
    """Metrics and cost normalizers measured from the all-maximum baseline."""
    total_bits_sum: int = 0
    total_fusion_count: int = 0
    avg_k: float = DEFAULT_BASELINE_AVG_K
    loss_mean: float = 0.0
    loss_std: float = 0.0
    metric1_mean: float = 0.0
    metric2_mean: float = 0.0
    metric1_std: float = 0.0
    metric2_std: float = 0.0
    typical_bits_drop: float = 1.0
    typical_fusion_count: float = 1.0
    typical_k_drop: float = 1.0


@dataclass
class RewardWeights:
    """Active reward metadata and baseline thresholds for Stage 2."""
    baseline_metric1: float = 0.0
    baseline_metric2: float = 0.0
    acc_tolerance: float = DEFAULT_ACC_TOLERANCE
    stab_tolerance: float = DEFAULT_STAB_TOLERANCE
    stab_floor: float = DEFAULT_STAB_FLOOR
    margin_denom_floor: float = DEFAULT_MARGIN_DENOM_FLOOR
    reward_design: str = DEFAULT_REWARD_DESIGN


def calibrate_weights_from_baseline(
        baseline: BaselineCostStats,
        s: float = DEFAULT_S,
        ) -> RewardWeights:
    """Bind baseline metric denominators while keeping production defaults."""
    _ = s
    return RewardWeights(
        baseline_metric1=float(getattr(baseline, "metric1_mean", 0.0) or 0.0),
        baseline_metric2=float(getattr(baseline, "metric2_mean", 0.0) or 0.0),
    )


@dataclass
class EpisodeMetrics:
    """Precision and cross-trial stability metrics for one episode."""
    loss_mean: float = 0.0
    loss_std: float = 0.0
    metric1_mean: float = 0.0
    metric2_mean: float = 0.0
    metric1_std: float = 0.0
    metric2_std: float = 0.0
    loss_max: float = 0.0
    metric1_min: float = 0.0
    metric2_min: float = 0.0
    loss_trials: Tuple[float, ...] = field(default_factory=tuple)
    metric1_trials: Tuple[float, ...] = field(default_factory=tuple)
    metric2_trials: Tuple[float, ...] = field(default_factory=tuple)
    trial_seeds: Tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.loss_trials = tuple(float(value) for value in self.loss_trials)
        self.metric1_trials = tuple(float(value) for value in self.metric1_trials)
        self.metric2_trials = tuple(float(value) for value in self.metric2_trials)
        self.trial_seeds = tuple(int(value) for value in self.trial_seeds)


@dataclass
class RewardBreakdown:
    """Complete scalar and diagnostic output from ``compute_reward``."""
    reward: float
    priority: int
    invalid: bool

    shaping_raw: float = 0.0
    shaping_clipped: float = 0.0
    tier_bonus: float = 0.0
    margin_acc: float = 0.0
    cost_score: float = 0.0
    p3_metric_margin_reward: float = 0.0
    stability_penalty: float = 0.0
    invalid_term: float = 0.0
    metric_ok: bool = False
    stab_ok: bool = False
    loss_ok: bool = True
    near_miss: bool = False
    acc_worst_deficit_norm: float = 0.0
    acc_barrier_sat: float = 0.0
    acc_barrier_vio: float = 0.0
    stab_barrier: float = 0.0
    worst_signed_margin: float = 0.0
    acc_violation_m1: float = 0.0
    acc_violation_m2: float = 0.0
    margin_m1: float = 0.0
    margin_m2: float = 0.0
    bits_norm: float = 0.0
    fusion_norm: float = 0.0
    k_norm: float = 0.0
    stab_excess_m1: float = 0.0
    stab_excess_m2: float = 0.0
    stab_excess_loss: float = 0.0
    fusion_gain: float = 0.0
    cost_fusion_bonus: float = 0.0
    cost_truncation_bonus: float = 0.0
    cost_bits_tiebreaker: float = 0.0
    cost_truncation_step_gain: float = 0.0
    cost_rank_score: float = 0.0
    cost_rank_fusion: float = 0.0
    cost_rank_truncation: float = 0.0
    cost_rank_bits: float = 0.0
    pareto_event_kind: str = ""
    pareto_action_hash: str = ""
    pareto_frontier_removed: int = 0
    r_bits: float = 0.0
    r_fusion: float = 0.0
    r_k: float = 0.0
    r_invalid: float = 0.0
    bits_drop: float = 0.0
    k_drop: float = 0.0
    fusion_count: float = 0.0
    acc_violation: float = 0.0
    stab_violation: float = 0.0
    optimizer_cost_terms: Any = field(default_factory=lambda: ["total_bits_sum", "fusion_count"])
    optimizer_validity_terms: Any = field(default_factory=lambda: ["invalid_chain", "optimizer_valid", "any_invalid"])
    optimizer_diagnostic_terms: Any = field(default_factory=lambda: ["q_bits", "q_head_bits", "q_tail_bits"])
    mpc_truncation_cost_enabled: bool = True
    mpc_truncation_term: str = "avg_k"
    loss_precision_probability: float = 0.0
    metric1_precision_probability: float = 0.0
    metric2_precision_probability: float = 0.0
    loss_stability_probability: float = 0.0
    metric1_stability_probability: float = 0.0
    metric2_stability_probability: float = 0.0
    q_precision: float = 0.0
    q_stability: float = 0.0
    precision_signal: float = 0.0
    stability_signal: float = 0.0
    variable_cost: float = 0.0
    compute_saving: float = 0.0
    communication_saving: float = 0.0
    robust_floor: float = 0.0
    secondary_progress: float = 0.0
    ppo_resource_score: float = 0.0
    compute_shapley_credit: float = 0.0
    communication_shapley_credit: float = 0.0
    layer_resource_rewards: Any = field(default_factory=list)
    slot_resource_rewards: Any = field(default_factory=list)
    constraint_policy: str = ""


def boundary_signal(p: float, eps: float = 1.0e-8) -> float:
    """Return the clipped log-distance from the online probability gate."""
    probability = float(p)
    epsilon = float(eps)
    if not math.isfinite(probability):
        raise ValueError("p must be finite")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("eps must be finite and positive")
    probability = float(np.clip(probability, 0.0, 1.0))
    return float(np.clip(
        math.log((probability + epsilon) / (0.5 + epsilon)), -1.0, 1.0,
    ))


_ROBUST_PROBABILITY_FIELDS = (
    "loss_precision_probability",
    "metric1_precision_probability",
    "metric2_precision_probability",
    "loss_stability_probability",
    "metric1_stability_probability",
    "metric2_stability_probability",
)


def _finite_unit_interval(name: str, value: Any) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite and in [0, 1]") from exc
    if not math.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return normalized


def _resource_objective_diagnostics(
        objective: Optional[Mapping[str, Any]],
        ppo_resource_score: float,
        ) -> Mapping[str, Any]:
    """Validate and own the optional layerwise dual-resource diagnostics."""
    score = _finite_unit_interval("ppo_resource_score", ppo_resource_score)
    if objective is None:
        return {
            "compute_saving": 0.0,
            "communication_saving": 0.0,
            "robust_floor": 0.0,
            "secondary_progress": 0.0,
            "ppo_resource_score": score,
            "compute_shapley_credit": 0.0,
            "communication_shapley_credit": 0.0,
            "layer_resource_rewards": [],
            "slot_resource_rewards": [],
        }

    scalar_fields = (
        "compute_saving",
        "communication_saving",
        "robust_floor",
        "secondary_progress",
        "ppo_resource_score",
        "compute_shapley_credit",
        "communication_shapley_credit",
    )
    diagnostics = {
        field_name: _finite_unit_interval(field_name, objective[field_name])
        for field_name in scalar_fields
    }
    if not math.isclose(
            diagnostics["ppo_resource_score"], score,
            rel_tol=0.0, abs_tol=1.0e-12,
    ):
        raise ValueError(
            "external_resource_objective ppo_resource_score does not match "
            "external_cost_score"
        )
    diagnostics["layer_resource_rewards"] = [
        float(value) for value in objective.get("layer_resource_rewards", ())
    ]
    diagnostics["slot_resource_rewards"] = [
        [float(value) for value in row]
        for row in objective.get("slot_resource_rewards", ())
    ]
    return diagnostics


def robust_constrained_reward(
        assessment: Any,
        invalid: bool,
        variable_cost: float,
        eps: float = 1.0e-8,
        ) -> Tuple[float, int, float, float]:
    """Return robust reward, priority, and both boundary signals."""
    cost = _finite_unit_interval("variable_cost", variable_cost)

    if assessment is None:
        if not invalid:
            raise ValueError("robust constrained reward requires a statistical assessment")
        probabilities = {field_name: 0.0 for field_name in _ROBUST_PROBABILITY_FIELDS}
    else:
        probabilities = {
            field_name: _finite_unit_interval(field_name, getattr(assessment, field_name))
            for field_name in _ROBUST_PROBABILITY_FIELDS
        }

    q_precision = min(
        probabilities[field_name] for field_name in _ROBUST_PROBABILITY_FIELDS[:3]
    )
    q_stability = min(
        probabilities[field_name] for field_name in _ROBUST_PROBABILITY_FIELDS[3:]
    )
    precision_signal = boundary_signal(q_precision, eps)
    stability_signal = boundary_signal(q_stability, eps)

    # Accuracy and stability violations never receive resource-saving credit.
    if invalid:
        reward = -5.0
        priority = 1
    elif q_precision < 0.5:
        reward = -3.0 + 0.5 * precision_signal
        priority = 1
    elif q_stability < 0.5:
        reward = -1.5 + 0.5 * stability_signal
        priority = 2
    else:
        reward = 1.0 + cost + 0.0005 * (precision_signal + stability_signal)
        priority = 3
    return (
        float(reward),
        int(priority),
        float(precision_signal),
        float(stability_signal),
    )


def compute_reward(
        metrics: EpisodeMetrics,
        opt_signals: Any,
        action_avg_k: float,
        baseline: BaselineCostStats,
        *,
        weights: Optional[RewardWeights] = None,
        acc_threshold: Optional[float] = None,
        acc_threshold_m2: Optional[float] = None,
        stab_threshold: Optional[float] = None,
        any_invalid: Optional[bool] = None,
        action_hash: Optional[str] = None,
        external_cost_score: Optional[float] = None,
        external_cost_rank: Optional[float] = None,
        external_resource_objective: Optional[Mapping[str, Any]] = None,
        loss_threshold: Optional[float] = None,
        constraint_assessment: Any = None,
        ) -> RewardBreakdown:
    """Compute the production Stage-2 ``robust_constrained`` reward breakdown."""
    _ = (
        metrics,
        action_avg_k,
        baseline,
        acc_threshold,
        acc_threshold_m2,
        stab_threshold,
        action_hash,
        external_cost_rank,
        loss_threshold,
    )
    weights = weights or RewardWeights()
    design = str(getattr(weights, "reward_design", DEFAULT_REWARD_DESIGN)).strip().lower()
    if design != "robust_constrained":
        raise ValueError(
            f"Unsupported Stage-2 reward_design={design!r}; "
            "only 'robust_constrained' is supported."
        )

    invalid = bool(any_invalid) if any_invalid is not None else bool(
        getattr(opt_signals, "any_invalid", False)
    )
    if not invalid and external_cost_score is None:
        raise ValueError(
            "robust_constrained valid candidate requires external_cost_score"
        )
    raw_variable_cost = 0.0 if external_cost_score is None else external_cost_score
    reward, priority, precision_signal, stability_signal = robust_constrained_reward(
        constraint_assessment,
        invalid=invalid,
        variable_cost=raw_variable_cost,
    )
    variable_cost = float(raw_variable_cost)
    resource_diagnostics = _resource_objective_diagnostics(
        external_resource_objective, variable_cost,
    )
    probabilities = (
        {field_name: 0.0 for field_name in _ROBUST_PROBABILITY_FIELDS}
        if constraint_assessment is None
        else {
            field_name: float(getattr(constraint_assessment, field_name))
            for field_name in _ROBUST_PROBABILITY_FIELDS
        }
    )
    q_precision = min(
        probabilities[field_name] for field_name in _ROBUST_PROBABILITY_FIELDS[:3]
    )
    q_stability = min(
        probabilities[field_name] for field_name in _ROBUST_PROBABILITY_FIELDS[3:]
    )
    metric_ok = bool(priority >= 2) and not invalid
    stab_ok = bool(priority == 3) and metric_ok
    return RewardBreakdown(
        reward=float(reward),
        priority=int(priority),
        invalid=invalid,
        metric_ok=metric_ok,
        stab_ok=stab_ok,
        loss_ok=bool(probabilities["loss_precision_probability"] >= 0.5) and not invalid,
        cost_score=float(variable_cost) if stab_ok else 0.0,
        variable_cost=float(variable_cost),
        constraint_policy="bootstrap_5x3_v1",
        q_precision=float(q_precision),
        q_stability=float(q_stability),
        precision_signal=float(precision_signal),
        stability_signal=float(stability_signal),
        **resource_diagnostics,
        **probabilities,
    )
