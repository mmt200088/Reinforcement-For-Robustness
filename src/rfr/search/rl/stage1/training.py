"""Stage-1 GAE, standard PPO updates, and shared single/multi-GPU rollout collection."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, kl_divergence

from rfr.search.rl.stage1 import config as stage1_config
from rfr.search.rl.stage1.env import TransformerOptEnv
from rfr.search.rl.stage1.rollout import (
    _stage1_logits_tensors_to_numpy_list,
    _stage1_scalar_tensors_to_float_list,
)


def _resolve_runtime_device(device):
    """Normalize unindexed ``cuda`` devices to the active CUDA device index."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def compute_gae_batch(
    workflow,
    rewards,
    values,
    dones,
    gamma=stage1_config.PPO_GAMMA,
    lam=stage1_config.PPO_LAMBDA,
):
    """Batch GAE over complete episodes while staying on the tensor device."""
    del workflow
    advantages = torch.zeros_like(rewards, dtype=torch.float32)
    gae = torch.zeros(rewards.size(0), dtype=torch.float32, device=rewards.device)

    for t in range(rewards.size(1) - 1, -1, -1):
        if t == rewards.size(1) - 1:
            next_value = torch.zeros_like(gae)
        else:
            next_value = values[:, t + 1]
        not_done = 1.0 - dones[:, t]
        delta = rewards[:, t] + gamma * next_value * not_done - values[:, t]
        gae = delta + gamma * lam * not_done * gae
        advantages[:, t] = gae

    returns = advantages + values
    return advantages, returns


def ppo_update_gtrxl(
    workflow,
    gtrxl_net,
    optimizer,
    buffer,
    device,
    mini_batch_episodes=stage1_config.GTRXL_MINI_BATCH_EPISODES,
    entropy_coef=None,
    ppo_update_step=0,
):
    """Run one standard PPO-Clip update with exact analytical KL early stopping."""
    if entropy_coef is None:
        entropy_coef = workflow.get_current_entropy_coef()
    entropy_coef = float(entropy_coef)

    device = _resolve_runtime_device(device)
    _u_seed = (
        int(getattr(workflow, "random_seed", 42))
        ^ (int(ppo_update_step) * 2654435761)
    ) & 0x7FFFFFFFFFFFFFFF
    perm_generator = torch.Generator(device=device)
    perm_generator.manual_seed(_u_seed)

    use_safe_lagrangian = bool(getattr(gtrxl_net, "enable_cost_critic", False))

    if use_safe_lagrangian:
        (
            cont_features,
            layer_indices,
            prev_g_actions,
            actions_g,
            old_logprobs,
            old_logits,
            rewards,
            values,
            dones,
            costs,
            cost_values,
        ) = buffer.get_batch(device, include_cost=True)
    else:
        (
            cont_features,
            layer_indices,
            prev_g_actions,
            actions_g,
            old_logprobs,
            old_logits,
            rewards,
            values,
            dones,
        ) = buffer.get_batch(device)
        costs = None
        cost_values = None

    n_eps = cont_features.size(0)
    adv_r, returns = compute_gae_batch(workflow, rewards, values, dones)

    with torch.no_grad():
        ret_var = returns.reshape(-1).var(unbiased=False)
        if float(ret_var.item()) > 1e-12:
            ev_pre = float(
                (1.0 - (returns - values).reshape(-1).var(unbiased=False) / ret_var).item()
            )
        else:
            ev_pre = 0.0

    cost_ev_pre = None
    lagrange_lambda = None
    lagrange_integral = None
    mean_cost_signal = None
    cost_returns_normalized = None
    cost_values_normalized = None

    if use_safe_lagrangian:
        from rfr.search.rl.stage1.policy import RunningMeanStd

        adv_c, cost_returns = compute_gae_batch(workflow, costs, cost_values, dones)
        with torch.no_grad():
            cret_var = cost_returns.reshape(-1).var(unbiased=False)
            if float(cret_var.item()) > 1e-12:
                cost_ev_pre = float(
                    (
                        1.0
                        - (cost_returns - cost_values).reshape(-1).var(unbiased=False)
                        / cret_var
                    ).item()
                )
            else:
                cost_ev_pre = 0.0
            mean_cost_signal = float(costs.sum(dim=1).mean().item())

        # PI-Lagrangian dual update with symmetric integral anti-windup (Stooke et al., ICML 2020)
        cost_error = mean_cost_signal - float(stage1_config.SAFE_LAGRANGIAN_COST_LIMIT)
        integral_error = float(
            np.clip(
                cost_error,
                -float(stage1_config.SAFE_LAGRANGIAN_INTEGRAL_ERR_CLIP),
                float(stage1_config.SAFE_LAGRANGIAN_INTEGRAL_ERR_CLIP),
            )
        )
        prev_integral = float(
            getattr(
                workflow,
                "lagrange_integral",
                stage1_config.SAFE_LAGRANGIAN_LAMBDA_INIT,
            )
        )
        lagrange_integral = float(
            np.clip(
                prev_integral + float(stage1_config.SAFE_LAGRANGIAN_KI) * integral_error,
                0.0,
                float(stage1_config.SAFE_LAGRANGIAN_LAMBDA_MAX),
            )
        )
        lagrange_lambda = float(
            np.clip(
                lagrange_integral + float(stage1_config.SAFE_LAGRANGIAN_KP) * cost_error,
                0.0,
                float(stage1_config.SAFE_LAGRANGIAN_LAMBDA_MAX),
            )
        )
        workflow.lagrange_integral = lagrange_integral
        workflow.lagrange_lambda = lagrange_lambda

        # Combine raw GAE advantages BEFORE standardization to preserve exact KKT shadow price.
        advantages = adv_r - lagrange_lambda * adv_c

        if getattr(workflow, "cost_return_normalizer", None) is None:
            workflow.cost_return_normalizer = RunningMeanStd()
        workflow.cost_return_normalizer.update(cost_returns)
        cost_returns_normalized = workflow.cost_return_normalizer.normalize(cost_returns).to(
            device=device, dtype=torch.float32
        )
        cost_values_normalized = workflow.cost_return_normalizer.normalize(cost_values).to(
            device=device, dtype=torch.float32
        )
    else:
        advantages = adv_r

    adv_flat = advantages.reshape(-1)
    adv_std = adv_flat.std(unbiased=False)
    if float(adv_std.item()) > 1e-8:
        advantages = (advantages - adv_flat.mean()) / (adv_std + 1e-8)

    workflow.return_normalizer.update(returns)
    returns_normalized = workflow.return_normalizer.normalize(returns).to(
        device=device, dtype=torch.float32
    )
    values_normalized = workflow.return_normalizer.normalize(values).to(
        device=device, dtype=torch.float32
    )

    huber_loss_fn = nn.HuberLoss(reduction="none", delta=1.0)
    policy_loss_sum = torch.zeros((), device=device)
    value_loss_sum = torch.zeros((), device=device)
    cost_value_loss_sum = torch.zeros((), device=device)
    entropy_sum = torch.zeros((), device=device)
    clip_frac_sum = torch.zeros((), device=device)
    total_mb_count = 0
    last_epoch_kl = 0.0
    n_epochs_ran = 0
    kl_early_stop = False

    was_training = bool(gtrxl_net.training)
    gtrxl_net.eval()
    try:
        for _epoch in range(stage1_config.PPO_K_EPOCHS):
            if kl_early_stop:
                break
            n_epochs_ran += 1
            ep_indices = torch.randperm(n_eps, generator=perm_generator, device=device)
            epoch_kl_acc_t = torch.zeros((), device=device)
            epoch_kl_count = 0

            for start in range(0, n_eps, mini_batch_episodes):
                end = min(start + mini_batch_episodes, n_eps)
                mb_idx = ep_indices[start:end]

                mb_cont = cont_features[mb_idx]
                mb_layer = layer_indices[mb_idx]
                mb_prev_g = prev_g_actions[mb_idx]
                mb_act_g = actions_g[mb_idx]
                mb_old_lp = old_logprobs[mb_idx]
                mb_old_logits = old_logits[mb_idx]
                mb_adv = advantages[mb_idx]
                mb_ret = returns_normalized[mb_idx]
                mb_old_val = values_normalized[mb_idx]

                if use_safe_lagrangian:
                    (
                        new_logprobs,
                        entropy,
                        new_values_raw,
                        new_cost_values_raw,
                        new_logits,
                    ) = gtrxl_net.evaluate_actions(
                        mb_cont,
                        mb_layer,
                        mb_prev_g,
                        mb_act_g,
                        return_logits=True,
                        return_cost_value=True,
                    )
                else:
                    new_logprobs, entropy, new_values_raw, new_logits = gtrxl_net.evaluate_actions(
                        mb_cont,
                        mb_layer,
                        mb_prev_g,
                        mb_act_g,
                        return_logits=True,
                    )
                    new_cost_values_raw = None

                new_logprobs_flat = new_logprobs.reshape(-1)
                entropy_flat = entropy.reshape(-1)
                new_values_flat = new_values_raw.reshape(-1)
                mb_old_lp_flat = mb_old_lp.reshape(-1)
                mb_adv_flat = mb_adv.reshape(-1)
                mb_ret_flat = mb_ret.reshape(-1)
                mb_old_val_flat = mb_old_val.reshape(-1)

                ratios = torch.exp(new_logprobs_flat - mb_old_lp_flat)
                surr1 = ratios * mb_adv_flat
                surr2 = (
                    torch.clamp(
                        ratios,
                        1.0 - stage1_config.PPO_EPS_CLIP,
                        1.0 + stage1_config.PPO_EPS_CLIP,
                    )
                    * mb_adv_flat
                )
                policy_loss = -torch.min(surr1, surr2).mean()

                new_values_norm = workflow.return_normalizer.normalize(new_values_flat)
                value_clipped = mb_old_val_flat + torch.clamp(
                    new_values_norm - mb_old_val_flat,
                    -stage1_config.VALUE_CLIP_RANGE,
                    stage1_config.VALUE_CLIP_RANGE,
                )
                vl_unclipped = huber_loss_fn(new_values_norm, mb_ret_flat)
                vl_clipped = huber_loss_fn(value_clipped, mb_ret_flat)
                value_loss = torch.max(vl_unclipped, vl_clipped).mean()

                mean_entropy = entropy_flat.mean()
                if use_safe_lagrangian:
                    mb_cost_ret_flat = cost_returns_normalized[mb_idx].reshape(-1)
                    mb_old_cval_flat = cost_values_normalized[mb_idx].reshape(-1)
                    new_cval_norm = workflow.cost_return_normalizer.normalize(
                        new_cost_values_raw.reshape(-1)
                    )
                    cval_clipped = mb_old_cval_flat + torch.clamp(
                        new_cval_norm - mb_old_cval_flat,
                        -stage1_config.VALUE_CLIP_RANGE,
                        stage1_config.VALUE_CLIP_RANGE,
                    )
                    cvl_unclipped = huber_loss_fn(new_cval_norm, mb_cost_ret_flat)
                    cvl_clipped = huber_loss_fn(cval_clipped, mb_cost_ret_flat)
                    cost_value_loss = torch.max(cvl_unclipped, cvl_clipped).mean()
                    loss = (
                        policy_loss
                        + stage1_config.PPO_VALUE_COEF * value_loss
                        + stage1_config.PPO_COST_VALUE_COEF * cost_value_loss
                        - entropy_coef * mean_entropy
                    )
                else:
                    cost_value_loss = None
                    loss = (
                        policy_loss
                        + stage1_config.PPO_VALUE_COEF * value_loss
                        - entropy_coef * mean_entropy
                    )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(gtrxl_net.parameters(), 0.5)
                optimizer.step()

                with torch.no_grad():
                    exact_kl_t = kl_divergence(
                        Categorical(logits=mb_old_logits),
                        Categorical(logits=new_logits),
                    ).mean()
                    clip_frac_t = (
                        (torch.abs(ratios - 1.0) > stage1_config.PPO_EPS_CLIP)
                        .float()
                        .mean()
                    )

                epoch_kl_acc_t += exact_kl_t.detach()
                epoch_kl_count += 1
                policy_loss_sum += policy_loss.detach()
                value_loss_sum += value_loss.detach()
                if cost_value_loss is not None:
                    cost_value_loss_sum += cost_value_loss.detach()
                entropy_sum += mean_entropy.detach()
                clip_frac_sum += clip_frac_t.detach()
                total_mb_count += 1

            if epoch_kl_count > 0:
                last_epoch_kl = float((epoch_kl_acc_t / float(epoch_kl_count)).item())
                if last_epoch_kl > 1.5 * stage1_config.GTRXL_KL_TARGET:
                    kl_early_stop = True
    finally:
        gtrxl_net.train(was_training)

    denom = float(max(1, total_mb_count))
    policy_loss_val = float((policy_loss_sum / denom).item())
    value_loss_val = float((value_loss_sum / denom).item())
    entropy_val = float((entropy_sum / denom).item())
    clip_fraction_val = float((clip_frac_sum / denom).item())
    metrics = {
        "policy_loss": policy_loss_val,
        "value_loss": value_loss_val,
        "entropy": entropy_val,
        "exact_kl": float(last_epoch_kl),
        "kl_early_stop": bool(kl_early_stop),
        "clip_fraction": clip_fraction_val,
        "explained_variance": float(ev_pre),
        "n_epochs_ran": int(n_epochs_ran),
        "lr": float(optimizer.param_groups[0]["lr"]),
        "entropy_coef": float(entropy_coef),
    }
    if use_safe_lagrangian:
        metrics["cost_value_loss"] = float((cost_value_loss_sum / denom).item())
        metrics["cost_explained_variance"] = float(cost_ev_pre)
        metrics["lagrange_lambda"] = float(lagrange_lambda)
        metrics["lagrange_integral"] = float(lagrange_integral)
        metrics["mean_cost_signal"] = float(mean_cost_signal)
    return policy_loss_val, value_loss_val, entropy_val, metrics


def collect_stage1_episode(
    *,
    env,
    policy,
    device,
    total_layers,
    episode_seed=None,
):
    """Collect one complete Stage-1 episode (shared by single-GPU and multi-GPU paths)."""
    from rfr.search.rl.stage1.parallel_runner import EpisodeRollout

    device = _resolve_runtime_device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    total_layers = int(total_layers)
    env.reset()
    prev_g_idx = int(stage1_config.SOS_TOKEN_GELU)

    seq_cont_feats = torch.empty(
        (1, total_layers, stage1_config.POLICY_CONTINUOUS_DIM),
        dtype=torch.float32,
        device=device,
    )
    seq_layer_indices = torch.empty(
        (1, total_layers), dtype=torch.long, device=device,
    )
    seq_prev_g = torch.empty(
        (1, total_layers), dtype=torch.long, device=device,
    )

    cont_features = []
    layer_indices = []
    prev_g_actions = []
    actions_g = []
    dones = []
    logprob_tensors = []
    value_tensors = []
    cost_value_tensors = []
    logits_tensors = []
    terminal_info = {}
    use_cost_critic = bool(getattr(policy, "enable_cost_critic", False))

    sample_generator = None
    if episode_seed is not None:
        sample_generator = torch.Generator(device=device)

    was_training = bool(policy.training)
    policy.eval()
    try:
        for step in range(total_layers):
            cont_feat_record = np.asarray(env.get_policy_cont_features(), dtype=np.float32)
            cont_feat_t = torch.as_tensor(
                cont_feat_record, dtype=torch.float32, device=device
            )

            seq_cont_feats[0, step].copy_(cont_feat_t)
            seq_layer_indices[0, step] = int(step)
            seq_prev_g[0, step] = int(prev_g_idx)

            full_cont = seq_cont_feats[:, : step + 1, :]
            full_layer = seq_layer_indices[:, : step + 1]
            full_prev_g = seq_prev_g[:, : step + 1]

            if sample_generator is not None:
                sample_generator.manual_seed((int(episode_seed) + step) & 0x7FFFFFFFFFFFFFFF)

            with torch.no_grad():
                if use_cost_critic:
                    gelu_action, logprob, value, cost_value, logits = (
                        policy.get_action_and_logprob(
                            full_cont,
                            full_layer,
                            full_prev_g,
                            return_logits=True,
                            generator=sample_generator,
                            return_cost_value=True,
                        )
                    )
                    cost_value_tensors.append(cost_value.detach().reshape(()))
                else:
                    gelu_action, logprob, value, logits = policy.get_action_and_logprob(
                        full_cont,
                        full_layer,
                        full_prev_g,
                        return_logits=True,
                        generator=sample_generator,
                    )

            gelu_action_idx = int(gelu_action.item())
            _next_state, _step_reward, done, info = env.step(gelu_action_idx)

            logprob_tensors.append(logprob.detach().reshape(()))
            value_tensors.append(value.detach().reshape(()))
            logits_tensors.append(logits.detach())

            cont_features.append(cont_feat_record)
            layer_indices.append(int(step))
            prev_g_actions.append(int(prev_g_idx))
            actions_g.append(gelu_action_idx)
            dones.append(float(done))

            prev_g_idx = gelu_action_idx
            if done:
                terminal_info = info
    finally:
        policy.train(was_training)

    logprob_values = _stage1_scalar_tensors_to_float_list(logprob_tensors)
    critic_values = _stage1_scalar_tensors_to_float_list(value_tensors)
    cost_critic_values = (
        _stage1_scalar_tensors_to_float_list(cost_value_tensors)
        if use_cost_critic
        else None
    )
    old_logits_list = _stage1_logits_tensors_to_numpy_list(logits_tensors)
    layer_rewards = [
        float(r)
        for r in terminal_info.get("layer_rewards", [0.0] * total_layers)
    ]
    episode_reward = float(
        terminal_info.get("episode_reward", sum(layer_rewards))
    )
    layer_costs = (
        [float(c) for c in terminal_info.get("layer_costs", [0.0] * total_layers)]
        if use_cost_critic
        else None
    )
    episode_cost_signal = float(terminal_info.get("episode_cost_signal", 0.0))
    feasible = bool(terminal_info.get("feasible", env.last_episode_feasible))

    metrics = env.current_episode_metrics
    episode_loss = float(metrics["loss"]) if metrics is not None else 0.0
    episode_metric1 = float(metrics["metric1"]) if metrics is not None else 0.0
    episode_metric2 = float(metrics["metric2"]) if metrics is not None else 0.0
    episode_output_kl = float(metrics.get("output_kl", 0.0)) if metrics is not None else 0.0
    episode_pinsker_bound = (
        float(metrics.get("pinsker_bound", stage1_config.pinsker_prob_bound(episode_output_kl)))
        if metrics is not None
        else 0.0
    )
    final_config_metrics = (
        {
            "loss": episode_loss,
            "metric1": episode_metric1,
            "metric2": episode_metric2,
            "output_kl": episode_output_kl,
            "pinsker_bound": episode_pinsker_bound,
            "cost": float(metrics["cost"]),
        }
        if metrics is not None
        else None
    )

    return EpisodeRollout(
        cont_features=cont_features,
        layer_indices=layer_indices,
        prev_g_actions=prev_g_actions,
        actions_g=actions_g,
        logprobs=logprob_values,
        old_logits=old_logits_list,
        rewards=layer_rewards,
        values=critic_values,
        dones=dones,
        episode_reward=episode_reward,
        episode_loss=episode_loss,
        episode_metric1=episode_metric1,
        episode_metric2=episode_metric2,
        episode_cost=float(env.accumulated_cost),
        feasible=feasible,
        gelu_config=list(env.gelu_config),
        softmax_config=list(env.softmax_config),
        episode_output_kl=episode_output_kl,
        final_config_metrics=final_config_metrics,
        costs=layer_costs,
        cost_values=cost_critic_values,
        episode_cost_signal=episode_cost_signal,
    )


def _stage1_collect_episode_in_worker(workflow, *, worker, episode_seed):
    """Run one Stage-1 episode on a multi-GPU worker via the shared collector."""
    return collect_stage1_episode(
        env=worker.env,
        policy=worker.gtrxl_replica,
        device=worker.device,
        total_layers=workflow.total_layers,
        episode_seed=episode_seed,
    )


def _build_stage1_parallel_runner(
    workflow,
    *,
    baseline_metrics,
    base_tot_c,
    kl_threshold,
    kl_temperature,
    prob_tolerance,
    eval_split_name,
    reward_mode=stage1_config.STAGE1_DEFAULT_REWARD_MODE,
):
    """Construct the Stage-1 multi-GPU rollout runner once at training start."""
    from rfr.search.rl.stage1.parallel_runner import build_stage1_parallel_runner
    from rfr.search.runtime.device_utils import parse_device_ids

    device_ids = parse_device_ids(workflow.stage1_rl_devices)
    if len(device_ids) < 1:
        return None

    num_metrics = workflow.get_num_metrics()
    total_layers = workflow.total_layers
    evaluator_self = workflow
    resolved_reward_mode = stage1_config.normalize_stage1_reward_mode(reward_mode)

    def env_factory(model, handler, device, eval_wrapper):
        del model, handler, device
        return TransformerOptEnv(
            total_layers,
            base_tot_c,
            baseline_metrics,
            eval_wrapper,
            kl_threshold=float(kl_threshold),
            kl_temperature=float(kl_temperature),
            prob_tolerance=float(prob_tolerance),
            num_metrics=num_metrics,
            reward_mode=resolved_reward_mode,
        )

    def collect_episode(*, worker, episode_seed):
        return _stage1_collect_episode_in_worker(
            evaluator_self,
            worker=worker,
            episode_seed=episode_seed,
        )

    return build_stage1_parallel_runner(
        primary_model=workflow.model,
        primary_handler=workflow.reversible_handler,
        evaluator=workflow,
        env_factory=env_factory,
        collect_episode_fn=collect_episode,
        device_ids=device_ids,
        eval_split_name=eval_split_name,
        kl_temperature=float(kl_temperature),
        log_fn=workflow.log,
    )
