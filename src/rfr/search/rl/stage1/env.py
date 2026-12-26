"""Stage-1 policy environment: 3-action layerwise GELU search with post-hoc feasible credit."""

from __future__ import annotations

import math
import numpy as np
from rfr.search.rl.stage1 import config as stage1_config


class TransformerOptEnv:
    """Autoregressive layer-by-layer GELU search environment (Softmax fixed at 6).

    Intermediate steps return reward 0.0 so infeasible episodes never receive
    myopic cost bribes. Once all layers are chosen and BERT is evaluated on the
    probe split, infeasible episodes receive a smooth bounded negative terminal
    reward ``[0, ..., 0, R_infeasible]`` in ``(-3, -1)``, while feasible
    episodes redistribute each layer's normalized cost saving back to its own
    step and place ``REWARD_FEASIBLE_BASE`` (1.0) at the terminal step so the
    episode total lies cleanly in ``[1.0, 2.0]``.
    """

    def __init__(
        self,
        total_layers,
        baseline_cost,
        baseline_metrics,
        evaluator,
        constraint_limits=None,
        num_metrics=2,
    ):
        self.total_layers = int(total_layers)
        if self.total_layers < 1:
            raise ValueError(f"total_layers must be >= 1, got {total_layers}")
        self.baseline_cost = float(baseline_cost)
        self.baseline_loss, self.baseline_p, self.baseline_s = baseline_metrics
        self.evaluator = evaluator
        self.num_metrics = int(num_metrics)

        if constraint_limits is None:
            self.constraint_limits = {
                "loss": float(self.baseline_loss * (1.0 + stage1_config.REWARD_THRESHOLD)),
                "metric1": float(self.baseline_p * (1.0 - stage1_config.REWARD_THRESHOLD)),
                "metric2": float(self.baseline_s * (1.0 - stage1_config.REWARD_THRESHOLD)),
            }
        else:
            self.constraint_limits = {
                "loss": float(constraint_limits["loss"]),
                "metric1": float(constraint_limits["metric1"]),
                "metric2": float(constraint_limits["metric2"]),
            }

        self.max_gelu_cost = float(stage1_config.GELU_COST[4])
        self.min_gelu_cost = float(stage1_config.GELU_COST[1])
        self.fixed_softmax_cost = float(
            stage1_config.SOFTMAX_COST[stage1_config.FIXED_SOFTMAX_DEGREE]
        )
        self.max_cost_per_layer = self.max_gelu_cost + self.fixed_softmax_cost

        self.current_episode_metrics = None
        self.last_episode_feasible = False
        self.last_layer_rewards = []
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

        layer_rewards, episode_reward, is_feasible = self._compute_terminal_rewards()
        self.last_episode_feasible = bool(is_feasible)
        self.last_layer_rewards = list(layer_rewards)
        info["feasible"] = bool(is_feasible)
        info["layer_rewards"] = list(layer_rewards)
        info["episode_reward"] = float(episode_reward)
        info["metrics"] = dict(self.current_episode_metrics)
        return self._get_state(), float(layer_rewards[-1]), True, info

    def _compute_terminal_rewards(self):
        """Evaluate the completed configuration and build per-layer rewards."""
        gelu_arr = np.array(self.gelu_config, dtype=int)
        softmax_arr = np.array(self.softmax_config, dtype=int)
        loss, m1, m2, _ = self.evaluator.evaluate_model(gelu_arr, softmax_arr)

        loss = float(loss)
        m1 = float(m1)
        m2 = float(m2)
        self.current_episode_metrics = {
            "loss": loss,
            "metric1": m1,
            "metric2": m2,
            "cost": float(self.accumulated_cost),
        }

        loss_limit = self.constraint_limits["loss"]
        m1_limit = self.constraint_limits["metric1"]
        m2_limit = self.constraint_limits["metric2"]

        is_feasible = (
            loss <= loss_limit
            and m1 >= m1_limit
            and (self.num_metrics == 1 or m2 >= m2_limit)
        )

        if not is_feasible:
            d_loss = max(0.0, (loss - loss_limit) / max(abs(loss_limit), 1e-6))
            d_m1 = max(0.0, (m1_limit - m1) / max(abs(m1_limit), 1e-6))
            d_m2 = (
                0.0
                if self.num_metrics == 1
                else max(0.0, (m2_limit - m2) / max(abs(m2_limit), 1e-6))
            )
            violation = d_loss + d_m1 + d_m2
            terminal_penalty = -(
                stage1_config.REWARD_INFEASIBLE_BASE
                + stage1_config.REWARD_INFEASIBLE_SCALE
                * math.tanh(stage1_config.REWARD_INFEASIBLE_STEEPNESS * violation)
            )
            layer_rewards = [0.0] * (self.total_layers - 1) + [float(terminal_penalty)]
            return layer_rewards, float(terminal_penalty), False

        max_saving_total = max(
            self.total_layers * (self.max_gelu_cost - self.min_gelu_cost),
            1e-8,
        )
        layer_rewards = [
            float((self.max_gelu_cost - float(stage1_config.GELU_COST[g])) / max_saving_total)
            for g in self.gelu_config
        ]
        layer_rewards[-1] = float(layer_rewards[-1] + stage1_config.REWARD_FEASIBLE_BASE)
        episode_reward = float(sum(layer_rewards))
        return layer_rewards, episode_reward, True
