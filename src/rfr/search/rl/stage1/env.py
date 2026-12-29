"""Stage-1 policy environment: 3-action layerwise GELU search with temperature-KL fidelity."""

from __future__ import annotations

import math
import numpy as np
from rfr.search.rl.stage1 import config as stage1_config


class TransformerOptEnv:
    """Autoregressive layer-by-layer GELU search environment (Softmax fixed at 6).

    Intermediate steps return reward 0.0 so infeasible episodes never receive
    myopic cost bribes. Once all layers are chosen and BERT is evaluated on the
    unlabeled calibration split, feasibility is determined purely by whether
    the temperature-softened output KL divergence against plaintext BERT stays
    within ``kl_threshold`` (derived from Pinsker's inequality ``2 * delta^2``).

    Infeasible episodes receive a smooth bounded negative terminal reward
    ``[0, ..., 0, R_infeasible]`` in ``(-1.0, 0.0)``. Feasible episodes
    redistribute each layer's normalized cost saving back to its own step so
    the episode total lies cleanly in ``[0.0, 1.0]`` without an artificial
    boundary base cliff.
    """

    def __init__(
        self,
        total_layers,
        baseline_cost,
        baseline_metrics,
        evaluator,
        kl_threshold=None,
        kl_temperature=stage1_config.STAGE1_KL_TEMPERATURE,
        prob_tolerance=stage1_config.STAGE1_PROB_DEVIATION_TOLERANCE,
        num_metrics=2,
        reward_mode=stage1_config.STAGE1_DEFAULT_REWARD_MODE,
    ):
        self.total_layers = int(total_layers)
        if self.total_layers < 1:
            raise ValueError(f"total_layers must be >= 1, got {total_layers}")
        self.baseline_cost = float(baseline_cost)
        self.baseline_loss, self.baseline_p, self.baseline_s = baseline_metrics
        self.evaluator = evaluator
        self.num_metrics = int(num_metrics)
        # TEMPORARY A/B SWITCH: shrunk_cliff vs safe_lagrangian.
        self.reward_mode = stage1_config.normalize_stage1_reward_mode(reward_mode)

        self.kl_temperature = float(kl_temperature)
        if self.kl_temperature <= 0.0:
            raise ValueError(f"kl_temperature must be > 0, got {kl_temperature!r}")
        self.prob_tolerance = float(prob_tolerance)
        if kl_threshold is None:
            self.kl_threshold = stage1_config.pinsker_kl_threshold(self.prob_tolerance)
        else:
            self.kl_threshold = float(kl_threshold)
            if self.kl_threshold <= 0.0:
                raise ValueError(f"kl_threshold must be > 0, got {kl_threshold!r}")

        self.max_gelu_cost = float(stage1_config.GELU_COST[4])
        self.min_gelu_cost = float(stage1_config.GELU_COST[1])
        self.fixed_softmax_cost = float(
            stage1_config.SOFTMAX_COST[stage1_config.FIXED_SOFTMAX_DEGREE]
        )
        self.max_cost_per_layer = self.max_gelu_cost + self.fixed_softmax_cost

        self.current_episode_metrics = None
        self.last_episode_feasible = False
        self.last_layer_rewards = []
        self.last_layer_costs = []
        self.last_episode_cost_signal = 0.0
        self.reset()

    def reset(self):
        """Reset episode state and return the initial 1-dim continuous feature."""
        self.current_layer = 0
        self.accumulated_cost = 0.0
        self.gelu_config = []
        self.softmax_config = []
        self.current_episode_metrics = None
        self.last_episode_feasible = False
        self.last_layer_rewards = []
        self.last_layer_costs = []
        self.last_episode_cost_signal = 0.0
        return self._get_state()

    def _cost_ratio(self) -> float:
        denom = max(self.baseline_cost, 1e-8)
        return float(np.clip(self.accumulated_cost / denom, 0.0, 1.0))

    def _get_state(self):
        """Return the objective, bias-free 1-dim continuous state ``[cost_ratio]``."""
        self._policy_cont_features = np.array([self._cost_ratio()], dtype=np.float32)
        return self._policy_cont_features.copy()

    def get_policy_cont_features(self):
        """Return the 1-dim continuous feature vector consumed by GTrXL."""
        return self._policy_cont_features.copy()

    def step(self, gelu_action_idx):
        """Apply one layer's GELU degree decision and advance to the next layer."""
        action_idx = int(gelu_action_idx)
        if action_idx not in stage1_config.GELU_MAP:
            raise ValueError(
                f"invalid Stage-1 action index {action_idx}; "
                f"expected one of {sorted(stage1_config.GELU_MAP)}"
            )

        layer_idx = self.current_layer
        gelu_degree = int(stage1_config.GELU_MAP[action_idx])
        softmax_degree = int(stage1_config.FIXED_SOFTMAX_DEGREE)

        self.gelu_config.append(gelu_degree)
        self.softmax_config.append(softmax_degree)
        self.accumulated_cost += (
            float(stage1_config.GELU_COST[gelu_degree]) + self.fixed_softmax_cost
        )

        info = {
            "layer_index": layer_idx,
            "curr_gelu_degree": gelu_degree,
            "curr_softmax_degree": softmax_degree,
            "accumulated_cost": float(self.accumulated_cost),
            "gelu_config": self.gelu_config.copy(),
            "softmax_config": self.softmax_config.copy(),
        }

        self.current_layer += 1

        if self.current_layer < self.total_layers:
            return self._get_state(), 0.0, False, info

        (
            layer_rewards,
            episode_reward,
            layer_costs,
            episode_cost_signal,
            is_feasible,
        ) = self._compute_terminal_rewards()
        self.last_episode_feasible = bool(is_feasible)
        self.last_layer_rewards = list(layer_rewards)
        self.last_layer_costs = list(layer_costs)
        self.last_episode_cost_signal = float(episode_cost_signal)
        info["feasible"] = bool(is_feasible)
        info["layer_rewards"] = list(layer_rewards)
        info["episode_reward"] = float(episode_reward)
        info["layer_costs"] = list(layer_costs)
        info["episode_cost_signal"] = float(episode_cost_signal)
        info["metrics"] = dict(self.current_episode_metrics)
        return self._get_state(), float(layer_rewards[-1]), True, info

    def _compute_terminal_rewards(self):
        """Evaluate output temperature-KL fidelity and build per-layer rewards (and costs)."""
        gelu_arr = np.array(self.gelu_config, dtype=int)
        softmax_arr = np.array(self.softmax_config, dtype=int)
        eval_out = self.evaluator.evaluate_model(gelu_arr, softmax_arr)
        if len(eval_out) != 5:
            raise ValueError(
                "Stage-1 fidelity evaluator must return "
                "(loss, metric1, metric2, time_ms, output_kl), "
                f"got tuple of length {len(eval_out)}"
            )
        loss, m1, m2, _time_ms, output_kl = eval_out

        loss = float(loss)
        m1 = float(m1)
        m2 = float(m2)
        output_kl = max(0.0, float(output_kl))
        pinsker_bound = stage1_config.pinsker_prob_bound(output_kl)
        self.current_episode_metrics = {
            "loss": loss,
            "metric1": m1,
            "metric2": m2,
            "output_kl": output_kl,
            "pinsker_bound": pinsker_bound,
            "cost": float(self.accumulated_cost),
        }

        is_feasible = bool(output_kl <= self.kl_threshold)
        denom = max(self.kl_threshold, 1e-12)
        violation_signed = (output_kl - self.kl_threshold) / denom
        violation_pos = max(0.0, violation_signed)

        max_saving_total = max(
            self.total_layers * (self.max_gelu_cost - self.min_gelu_cost),
            1e-8,
        )
        saving_layer_rewards = [
            float((self.max_gelu_cost - float(stage1_config.GELU_COST[g])) / max_saving_total)
            for g in self.gelu_config
        ]

        # TEMPORARY A/B SWITCH: Route B (Safe-RLHF decoupled Reward + smooth KL Cost).
        if self.reward_mode == stage1_config.STAGE1_REWARD_MODE_SAFE_LAGRANGIAN:
            episode_reward = float(sum(saving_layer_rewards))
            terminal_cost = float(
                violation_signed
                + 0.5
                * stage1_config.SAFE_LAGRANGIAN_COST_QUAD_RHO
                * (violation_pos ** 2)
            )
            layer_costs = [0.0] * (self.total_layers - 1) + [terminal_cost]
            return (
                saving_layer_rewards,
                episode_reward,
                layer_costs,
                terminal_cost,
                is_feasible,
            )

        zero_costs = [0.0] * self.total_layers
        if not is_feasible:
            terminal_penalty = -(
                stage1_config.REWARD_INFEASIBLE_SCALE
                * math.tanh(stage1_config.REWARD_INFEASIBLE_STEEPNESS * violation_pos)
            )
            layer_rewards = [0.0] * (self.total_layers - 1) + [float(terminal_penalty)]
            return layer_rewards, float(terminal_penalty), zero_costs, 0.0, False

        episode_reward = float(sum(saving_layer_rewards))
        return saving_layer_rewards, episode_reward, zero_costs, 0.0, True
