"""Stage-1 PPO constants and mutable rollout settings; no model execution."""

from __future__ import annotations


GELU_MAP = {0: 4, 1: 2, 2: 1}
GELU_COST = {4: 3.0, 2: 2.5, 1: 1.0}
NUM_GELU_ACTIONS = len(GELU_MAP)
SOFTMAX_COST = {6: 3.0, 5: 2.5, 4: 2.0, 3: 1.5, 2: 1.0}
FIXED_SOFTMAX_DEGREE = 6
STAGE1_ORIGINAL_FUNCTION_DEGREE = -1


PPO_GAMMA = 1.0
PPO_LAMBDA = 0.95
PPO_EPS_CLIP = 0.2
PPO_K_EPOCHS = 4
PPO_VALUE_COEF = 0.5
PPO_ADAM_EPS = 1e-5
PPO_WEIGHT_DECAY = 1e-4

PPO_MAX_EPISODES = 51000


PPO_UPDATE_INTERVAL = 32
PPO_BATCH_SIZE = 12 * PPO_UPDATE_INTERVAL


def set_ppo_update_interval(n):
    """Set the rollout interval before constructing the evaluator."""
    global PPO_UPDATE_INTERVAL, PPO_BATCH_SIZE
    n = int(n)
    if n <= 0:
        raise ValueError(f"ppo_update_interval 必须是正整数, 得到 {n}")
    PPO_UPDATE_INTERVAL = n
    PPO_BATCH_SIZE = 12 * n


REWARD_DROP_WARNING_THRESHOLD = 0.5


PPO_LR_INITIAL = 5e-5
PPO_ENTROPY_START = 0.02
PPO_ENTROPY_END = 0.001


# Safe-RLHF (ICLR 2024) decoupled dual-critic + anti-windup PI-Lagrangian (Stooke ICML 2020)
# parameters, validated across BERT-base MRPC / RTE / SST-2.
PPO_COST_VALUE_COEF = 0.5
SAFE_LAGRANGIAN_COST_QUAD_RHO = 0.5
SAFE_LAGRANGIAN_COST_LIMIT = 0.0
SAFE_LAGRANGIAN_LAMBDA_INIT = 0.25
SAFE_LAGRANGIAN_LAMBDA_MAX = 2.0
SAFE_LAGRANGIAN_KI = 0.005
SAFE_LAGRANGIAN_KP = 0.30
SAFE_LAGRANGIAN_INTEGRAL_ERR_CLIP = 1.0

# TEMPORARY A/B SWITCH: signed (baseline) vs nonneg (zero safe-side subsidy, d=0.005).
STAGE1_COST_MODE_SIGNED = "signed"
STAGE1_COST_MODE_NONNEG = "nonneg"
STAGE1_COST_MODES = (STAGE1_COST_MODE_SIGNED, STAGE1_COST_MODE_NONNEG)
STAGE1_DEFAULT_COST_MODE = STAGE1_COST_MODE_SIGNED
SAFE_LAGRANGIAN_NONNEG_COST_LIMIT = 0.005
SAFE_LAGRANGIAN_NONNEG_LAMBDA_MAX = 3.0


def normalize_stage1_cost_mode(raw_value):
    """Normalize and validate the temporary Stage-1 safety-cost mode switch."""
    if raw_value is None or str(raw_value).strip() == "":
        return STAGE1_DEFAULT_COST_MODE
    mode = str(raw_value).strip().lower().replace("-", "_")
    if mode not in STAGE1_COST_MODES:
        raise ValueError(
            f"stage1_cost_mode must be one of {STAGE1_COST_MODES}, got {raw_value!r}"
        )
    return mode

STAGE1_CALIB_SPLIT = "stage1_calib"
STAGE1_CALIB_SIZE = 512
STAGE1_KL_TEMPERATURE = 2.0
STAGE1_PROB_DEVIATION_TOLERANCE = 0.015


def pinsker_kl_threshold(prob_deviation_tolerance):
    """Derive a KL ceiling from max average probability deviation via Pinsker's inequality.

    For binary/categorical classification, enforcing ``mean_KL <= 2 * delta^2``
    is a sufficient condition (via Pinsker + Jensen) ensuring the calibration-set
    average absolute probability deviation does not exceed ``delta``.
    """
    delta = float(prob_deviation_tolerance)
    if not 0.0 < delta < 1.0:
        raise ValueError(
            f"stage1_prob_tolerance must be in (0, 1), got {prob_deviation_tolerance!r}"
        )
    return float(2.0 * delta * delta)


def pinsker_prob_bound(output_kl):
    """Map an output KL divergence to its Pinsker probability-deviation upper bound."""
    kl_val = max(0.0, float(output_kl))
    return float((0.5 * kl_val) ** 0.5)


VALUE_CLIP_RANGE = 0.2


POLICY_CONTINUOUS_DIM = 1
POLICY_POSITION_DIM = 16
POLICY_ACTION_DIM = 8
POLICY_PROJECTION_DIM = 16
SOS_TOKEN_GELU = NUM_GELU_ACTIONS


GTRXL_D_MODEL = 64
GTRXL_N_HEADS = 4
GTRXL_N_LAYERS = 3
GTRXL_D_FF = 128
GTRXL_DROPOUT = 0.0
GTRXL_KL_TARGET = 0.02
GTRXL_MINI_BATCH_EPISODES = 8


def resolve_ppo_learning_rate(raw_value, default_lr=PPO_LR_INITIAL):
    """Resolve a positive PPO learning rate."""
    if raw_value is None or raw_value == "":
        return float(default_lr), "default"

    try:
        lr = float(raw_value)
    except (TypeError, ValueError):
        return float(default_lr), "default"

    if not 0.0 < lr < 1.0:
        return float(default_lr), "default"
    return float(lr), "direct"
