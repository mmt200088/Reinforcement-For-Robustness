"""Stage-1 baseline, search loop and selected-config handoff; no Stage-2 execution."""

from __future__ import annotations

from collections import deque
import time
import math
from typing import Mapping
import numpy as np
import torch
import torch.optim as optim
from rfr.preparation.data.protocol import TRAIN_PROBE_SPLIT
from rfr.search.runtime.control import (
    PROGRESS_BOX_PPO_INTERVAL as NOISE_RL_PROGRESS_BOX_PPO_INTERVAL,
    STOP_FLAG_FILENAME as NOISE_STAGE_STOP_FLAG_FILENAME,
    consume_stop_flag as consume_stop_flag_file,
    format_eta_finish as _fmt_eta_finish,
    graceful_stop_requested as is_graceful_stop_requested,
    install_graceful_stop_handler,
    log_box as _log_rounded_box,
    reset_graceful_stop_state,
    uninstall_graceful_stop_handler,
    write_warning_report as _write_warning_report,
)
from rfr.common.report_format_utils import format_elapsed as _fmt_elapsed
from rfr.common.report_format_utils import progress_bar as _progress_bar
from rfr.search.runtime.elastic_gpu import (
    ElasticGPUFailure,
    is_recoverable_gpu_failure,
    raise_if_elastic_gpu_restart_requested,
)
from rfr.search.common.data_points import (
    RLDataPointWriter,
    make_unique_run_id,
)
import os
import hashlib
from rfr.search.rl.stage1 import config as stage1_config
from rfr.search.rl.stage1 import training as stage1_training
from rfr.search.rl.stage1.policy import GTrXLStrategyNetwork
from rfr.search.rl.stage1.rollout import RecurrentRolloutBuffer
from rfr.search.rl.stage1.env import TransformerOptEnv
from rfr.search.rl.stage1.wandb_logger import Stage1WandbLogger
from rfr.search.rl.stage1.swanlab_logger import Stage1SwanLabLogger
from rfr.search.common.run_artifacts import update_persistent_metadata_stage

def run_stage1(workflow):
    """Run Stage 1 and return its selected config and exact baseline vectors.

    Mutate the existing workflow/checkpoint state; never launch Stage 2 here.
    The normal-completion, interruption and comparator rules are unchanged.
    """
    workflow.log("\n" + "="*60)
    workflow.log("开始配置评估（STARTING CONFIGURATION EVALUATION）")
    if workflow.skip_stage1_rl:
        workflow.log("[信息] 第一阶段RL搜索已跳过（--skip-stage1-rl）。")
    workflow.log("="*60)

    base_gelu, base_softmax = workflow.get_stage1_exact_baseline_configuration()
    cost_ref_gelu, cost_ref_softmax = workflow.get_stage1_cost_reference_configuration()
    base_tot_c, base_g_c, base_s_c = workflow.get_simulated_cost(cost_ref_gelu, cost_ref_softmax)
    num_metrics = workflow.get_num_metrics()
    base_loss = base_p = base_s = None
    reward_reference_split = workflow.get_reward_reference_split_name()
    is_ppo_stage1 = (
        not workflow.skip_stage1_rl
        and workflow.blb_v3_search_backend == "ppo"
    )
    stage1_calib_split = (
        workflow.get_stage1_calib_split_name()
        if hasattr(workflow, "get_stage1_calib_split_name")
        else reward_reference_split
    )
    stage1_kl_temperature = float(
        getattr(workflow, "stage1_kl_temperature", stage1_config.STAGE1_KL_TEMPERATURE)
    )
    stage1_prob_tolerance = float(
        getattr(workflow, "stage1_prob_tolerance", stage1_config.STAGE1_PROB_DEVIATION_TOLERANCE)
    )
    stage1_kl_threshold = float(
        getattr(
            workflow,
            "stage1_kl_threshold",
            stage1_config.pinsker_kl_threshold(stage1_prob_tolerance),
        )
    )
    stage1_kl_threshold_mode = str(
        getattr(workflow, "stage1_kl_threshold_mode", "pinsker")
    )
    # TEMPORARY A/B SWITCH: shrunk_cliff vs safe_lagrangian.
    stage1_reward_mode = stage1_config.normalize_stage1_reward_mode(
        getattr(workflow, "stage1_reward_mode", stage1_config.STAGE1_DEFAULT_REWARD_MODE)
    )
    is_safe_lagrangian = (
        stage1_reward_mode == stage1_config.STAGE1_REWARD_MODE_SAFE_LAGRANGIAN
    )
    all4_ref_kl = None

    if workflow.skip_stage1_rl:
        workflow.log("\n--- 阶段1（Phase 1）: 已跳过（SKIPPED）（--skip-stage1-rl） ---")
        workflow.log("[信息] 基线建立已跳过，因其仅用于第一阶段RL搜索。")
        if workflow.run_output_dir:
            update_persistent_metadata_stage(
                workflow.run_output_dir, "stage1_search", "skipped")

    elif is_ppo_stage1:
        calib_dataset = (
            getattr(workflow, "dataset_splits", {}).get(stage1_calib_split)
            if isinstance(getattr(workflow, "dataset_splits", None), Mapping)
            else None
        )
        calib_count = len(calib_dataset) if calib_dataset is not None else int(
            getattr(workflow, "stage1_calib_size", stage1_config.STAGE1_CALIB_SIZE)
        )
        workflow.log(
            f"\n--- 阶段1（Phase 1）: 建立明文温度-KL参考基线 "
            f"(Establishing Plaintext Reference on {stage1_calib_split}, N={calib_count}) ---"
        )
        try:
            from rfr.search.runtime.probe_runner import (
                enable_cuda_reward_probe_fast_math,
            )
            enable_cuda_reward_probe_fast_math()
            if torch.cuda.is_available():
                workflow.log(
                    "  [stage1-eval] TF32 fast matmul enabled"
                    "（与 Stage-2 reward probe 同一设置）"
                )
        except Exception as _tf32_exc:
            workflow.log(f"  [stage1-eval] TF32 enable skipped: {_tf32_exc!r}")

        base_loss_val, base_p_val, base_s_val, base_time_val = (
            workflow.prepare_stage1_kl_reference(
                split_name=stage1_calib_split,
                temperature=stage1_kl_temperature,
            )
        )
        workflow.log(
            f"明文参考指标（Plaintext Reference on {stage1_calib_split}, N={calib_count}，仅作观测，不用于可行性判定）："
        )
        workflow.log(f"  {workflow._fmt_metrics(base_loss_val, base_p_val, base_s_val)}")
        workflow.log("  参考配置（Reference config）: 原始明文 GELU/Softmax（未安装多项式替换）")
        workflow.log(
            f"  成本参考（Cost reference）: GELU=4 / Softmax=6, "
            f"仿真成本（Sim Cost）={base_tot_c:.2f} "
            f"(GELU成本G={base_g_c:.2f}, Softmax成本S={base_s_c:.2f})"
        )

        base_loss = base_loss_val
        base_p = base_p_val
        base_s = base_s_val
        limit_loss = float(base_loss)
        limit_p = float(base_p)
        limit_s = float(base_s)

        _pinsker_delta = stage1_config.pinsker_prob_bound(stage1_kl_threshold)
        workflow.log(
            f"可行性约束（Output Temperature-KL Fidelity Constraint on {stage1_calib_split}）："
        )
        workflow.log(
            f"  KL(T={stage1_kl_temperature:g}) <= {stage1_kl_threshold:.6f} "
            f"(mode={stage1_kl_threshold_mode}, Pinsker 平均概率偏差上界 delta <= {_pinsker_delta * 100:.2f}%)"
        )
        try:
            _a4_l, _a4_m1, _a4_m2, _, _a4_kl = workflow.stage1_evaluate_fidelity(
                cost_ref_gelu,
                cost_ref_softmax,
                split=stage1_calib_split,
                temperature=stage1_kl_temperature,
            )
            all4_ref_kl = float(_a4_kl)
            workflow.log(
                f"  [参考锚点] 全4阶 GELU=[4]*{workflow.total_layers} / Softmax=[6]*{workflow.total_layers}: "
                f"KL(T={stage1_kl_temperature:g})={all4_ref_kl:.6f} "
                f"(Pinsker上界={stage1_config.pinsker_prob_bound(all4_ref_kl) * 100:.2f}%, "
                f"feasible={all4_ref_kl <= stage1_kl_threshold})"
            )
            if all4_ref_kl > stage1_kl_threshold:
                workflow.log(
                    f"  ⚠ 警告: 全4阶参考配置 KL={all4_ref_kl:.6f} 已高于阈值 {stage1_kl_threshold:.6f}，"
                    "建议适当放宽 --stage1-prob-tolerance 或 --stage1-kl-threshold。"
                )
        except Exception as _a4_exc:
            workflow.log(f"  [参考锚点] 全4阶 KL 预检跳过: {_a4_exc!r}")

    else:


        workflow.log(
            "\n--- 阶段1（Phase 1）: 建立基线 "
            "(Establishing Baseline on train_probe) ---"
        )
        if reward_reference_split != TRAIN_PROBE_SPLIT:
            raise RuntimeError(
                "Stage-1 baseline must use train_probe, got "
                f"{reward_reference_split!r}."
            )


        try:
            from rfr.search.runtime.probe_runner import (
                enable_cuda_reward_probe_fast_math,
            )
            enable_cuda_reward_probe_fast_math()
            if torch.cuda.is_available():
                workflow.log(
                    "  [stage1-eval] TF32 fast matmul enabled"
                    "（与 Stage-2 reward probe 同一设置）"
                )
        except Exception as _tf32_exc:
            workflow.log(f"  [stage1-eval] TF32 enable skipped: {_tf32_exc!r}")

        base_loss_val, base_p_val, base_s_val, base_time_val = workflow.stage1_evaluate(
            base_gelu,
            base_softmax,
            split=reward_reference_split,
        )

        workflow.log(f"基线指标（Baseline Metrics）（{reward_reference_split}）：")
        workflow.log(f"  {workflow._fmt_metrics(base_loss_val, base_p_val, base_s_val)}")
        workflow.log("  基线配置（Baseline config）: 原始明文 GELU/Softmax（未安装多项式替换）")
        workflow.log(
            f"  成本参考（Cost reference）: GELU=4 / Softmax=6, "
            f"仿真成本（Sim Cost）={base_tot_c:.2f} "
            f"(GELU成本G={base_g_c:.2f}, Softmax成本S={base_s_c:.2f})"
        )

        base_loss = base_loss_val
        base_p = base_p_val
        base_s = base_s_val


        limit_loss = base_loss * (1.0 + workflow.error_threshold)
        limit_p = base_p * (1.0 - workflow.correlation_drop_ratio)
        limit_s = base_s * (1.0 - workflow.correlation_drop_ratio)

        workflow.log("约束条件（Constraints）（基于 train_probe）：")
        workflow.log(f"  {workflow._fmt_constraints(limit_loss, limit_p, limit_s)}")


    episode_rewards = []
    episode_losses = []
    episode_metric1s = []
    episode_metric2s = []
    episode_output_kls = []
    episode_entropies = []
    best_config = None
    search_best_config = None
    global_best_config = None
    best_reward = float("-inf")
    best_cost = float("inf")
    best_output_kl = float("inf")
    stage1_completed_episodes = 0
    stage1_comparator_result = None

    if (
            not workflow.skip_stage1_rl
            and workflow.blb_v3_search_backend != "ppo"
    ):
        from rfr.common.json_utils import read_json_file
        from rfr.search.comparators.common.stage1_core import (
            Stage1Constraints,
            stage1_comparator_search_config,
            validate_stage1_comparator_setup,
        )
        from rfr.search.comparators.common.stage1_runner import (
            Stage1SearchGracefulStop,
            build_stage1_search_accounting,
            load_completed_search_result,
            run_stage1_search,
        )
        backend = workflow.blb_v3_search_backend
        if int(num_metrics) != 2:
            raise RuntimeError(
                "MRPC Stage-1 comparator requires accuracy and weighted_f1"
            )
        stage1_constraints = Stage1Constraints.from_baseline(
            baseline_loss=float(base_loss),
            baseline_metrics=(float(base_p), float(base_s)),
            loss_relative_tolerance=0.001,
            metric_relative_tolerance=0.001,
            metric_names=("accuracy", "weighted_f1"),
        )
        if (
                not math.isclose(
                    stage1_constraints.loss_max,
                    float(limit_loss),
                    rel_tol=0.0,
                    abs_tol=0.0,
                )
                or tuple(stage1_constraints.metric_mins)
                != (float(limit_p), float(limit_s))
        ):
            raise RuntimeError(
                "Stage-1 comparator runtime thresholds do not match the "
                "0.1% MRPC limits"
            )
        stage1_search_config = stage1_comparator_search_config(
            backend,
            bo_no_improvement_patience=(
                workflow.comparator_bo_stage1_no_improvement
            ),
            greedy_no_improvement_rounds=(
                workflow.comparator_greedy_stage1_no_improvement_rounds
            ),
            ga_update_generations=(
                workflow.comparator_ga_stage1_generations
            ),
        )
        validate_stage1_comparator_setup(
            backend=backend,
            config=stage1_search_config,
            num_layers=int(workflow.total_layers),
            constraints=stage1_constraints,
        )
        stage1_output_dir = os.path.join(
            workflow.run_output_dir
            or os.path.dirname(workflow.stage1_step_info_file),
            "stage1_comparator",
            backend,
        )
        preload_path = os.path.join(stage1_output_dir, "checkpoint.json")
        if not os.path.isfile(preload_path):
            preload_path = None
        stage1_comparator_stop_flag_path = os.path.join(
            stage1_output_dir,
            NOISE_STAGE_STOP_FLAG_FILENAME,
        )
        reset_graceful_stop_state()
        consume_stop_flag_file(stage1_comparator_stop_flag_path)
        install_graceful_stop_handler(log_fn=workflow.log)

        def stage1_comparator_stop_requested():
            return is_graceful_stop_requested(
                stage1_comparator_stop_flag_path
            )

        workflow.log(
            f"\n--- 阶段2（Phase 2）: {backend} Stage-1 search "
            "(train_probe) ---"
        )
        workflow.log(
            "  [优雅停止] 可发送一次 SIGINT，或创建 "
            f"{stage1_comparator_stop_flag_path}；当前候选完成并落盘后退出。"
        )
        try:
            in_memory_stage1_result = run_stage1_search(
                backend=backend,
                evaluator=workflow,
                num_layers=int(workflow.total_layers),
                constraints=stage1_constraints,
                config=stage1_search_config,
                output_dir=stage1_output_dir,
                manifest={
                    "backend": backend,
                    "model": str(getattr(
                        getattr(workflow.model, "config", None),
                        "_name_or_path",
                        type(workflow.model).__name__,
                    )),
                    "dataset": str(workflow.data_path),
                    "split": TRAIN_PROBE_SPLIT,
                    "dataset_protocol_hash": workflow.dataset_protocol_hash,
                    "stage1_bound_into_stage2": not workflow.comparator_stage1_only,
                    "stage2_backend": (
                        None if workflow.comparator_stage1_only else backend
                    ),
                },
                preload_path=preload_path,
                stop_requested=stage1_comparator_stop_requested,
            )
        except Stage1SearchGracefulStop as stopped:
            consume_stop_flag_file(stage1_comparator_stop_flag_path)
            if workflow.run_output_dir:
                update_persistent_metadata_stage(
                    workflow.run_output_dir,
                    "stage1_search",
                    "in_progress",
                    extra_fields={
                        "backend": backend,
                        "stopped_by": "graceful_stop",
                        "completed_evaluations": int(
                            stopped.observation_count
                        ),
                        "checkpoint_path": preload_path or os.path.join(
                            stage1_output_dir, "checkpoint.json"
                        ),
                    },
                )
            workflow.log(
                "  [优雅停止] Stage-1 comparator checkpoint 已安全落盘；"
                "下次用相同参数、不带 --fresh 启动即可续跑。"
            )
            raise SystemExit(0)
        finally:
            uninstall_graceful_stop_handler()
        stage1_comparator_result = load_completed_search_result(
            stage1_output_dir
        )
        if (
                stage1_comparator_result.as_dict()
                != in_memory_stage1_result.as_dict()
        ):
            raise RuntimeError(
                "in-memory Stage-1 result does not match its completed "
                "ordinary artifacts"
            )
        selected_stage1 = stage1_comparator_result.best
        if not selected_stage1.valid:
            raise RuntimeError(
                "Stage-1 comparator produced no valid configuration"
            )
        if (
                backend == "greedy"
                and stage1_comparator_result.termination_reason
                != "consecutive_no_improvement_rounds"
        ):
            raise RuntimeError(
                "Stage-1 Greedy did not verify every 1-opt and 2-opt "
                "local optimum"
            )
        if (
                backend == "coinn_ga"
                and (
                    stage1_comparator_result.termination_reason
                    != "completed_generations"
                    or int(
                        stage1_comparator_result.config.ga_update_generations
                    ) != workflow.comparator_ga_stage1_generations
                )
        ):
            raise RuntimeError(
                "Stage-1 COINN-GA did not satisfy its configured full-generation "
                "contract"
            )

        stage1_result_path = os.path.join(
            stage1_output_dir, "result.json",
        )
        with open(stage1_result_path, "rb") as result_handle:
            stage1_result_sha256 = hashlib.sha256(
                result_handle.read()
            ).hexdigest()
        stage1_manifest = read_json_file(
            os.path.join(stage1_output_dir, "manifest.json")
        )
        if not isinstance(stage1_manifest, Mapping):
            raise RuntimeError("Stage-1 manifest must be a JSON object")
        best_config = {
            "gelu": np.asarray(
                selected_stage1.gelu_degrees, dtype=int,
            ),
            "softmax": np.asarray(
                selected_stage1.softmax_degrees, dtype=int,
            ),
            "feasible": bool(selected_stage1.feasible),
            "selection_status": (
                "feasible"
                if selected_stage1.feasible
                else "least_violating"
            ),
            "backend": backend,
            "dataset_protocol_hash": workflow.dataset_protocol_hash,
            "evaluation": selected_stage1.as_dict(),
            "result_path": stage1_result_path,
            "result_sha256": stage1_result_sha256,
            "search_accounting": build_stage1_search_accounting(
                result=stage1_comparator_result,
                manifest=stage1_manifest,
            ),
        }
        search_best_config = best_config
        global_best_config = best_config
        best_cost = float(selected_stage1.cost)
        stage1_completed_episodes = int(
            stage1_comparator_result.evaluation_count
        )
        if workflow.run_output_dir:
            update_persistent_metadata_stage(
                workflow.run_output_dir,
                "stage1_search",
                (
                    "completed"
                    if selected_stage1.feasible
                    else "completed_infeasible"
                ),
                extra_fields={
                    "backend": backend,
                    "feasible": bool(selected_stage1.feasible),
                    "evaluation_count": stage1_completed_episodes,
                    "result_path": stage1_result_path,
                },
            )


    if (
            not workflow.skip_stage1_rl
            and workflow.blb_v3_search_backend == "ppo"
    ):
        workflow.log("\n--- 阶段2（Phase 2）: PPO强化学习训练（PPO Reinforcement Learning Training） ---")

        stage1_warning_file = os.path.join(os.path.dirname(workflow.step_info_file), "warning.txt")
        stage1_prev_avg_reward = [None]
        stage1_warnings = []

        gtrxl_net = GTrXLStrategyNetwork(
            num_layers=workflow.total_layers,
            d_model=stage1_config.GTRXL_D_MODEL,
            n_heads=stage1_config.GTRXL_N_HEADS,
            n_gtrxl_layers=stage1_config.GTRXL_N_LAYERS,
            d_ff=stage1_config.GTRXL_D_FF,
            dropout=stage1_config.GTRXL_DROPOUT,
            enable_cost_critic=is_safe_lagrangian,
        ).to(workflow.device)

        optimizer = optim.AdamW(
            gtrxl_net.parameters(),
            lr=workflow.stage1_ppo_lr_initial,
            eps=stage1_config.PPO_ADAM_EPS,
            weight_decay=stage1_config.PPO_WEIGHT_DECAY,
        )
        gtrxl_ppo_update_count = 0

        baseline_metrics = (base_loss, base_p, base_s)

        class RLEvaluatorWrapper:
            def __init__(wrapper_self, evaluator, split_name, temperature):
                wrapper_self.evaluator = evaluator
                wrapper_self.split_name = split_name
                wrapper_self.temperature = float(temperature)

            def evaluate_model(wrapper_self, gelu_arr, softmax_arr):
                return wrapper_self.evaluator.stage1_evaluate_fidelity(
                    gelu_arr,
                    softmax_arr,
                    split=wrapper_self.split_name,
                    temperature=wrapper_self.temperature,
                )

        online_reward_split = stage1_calib_split
        workflow.log(
            f"[信息] 使用无标签校准集 {online_reward_split} 进行温度-KL 保真度在线评估 "
            f"(T={stage1_kl_temperature:g}, KL <= {stage1_kl_threshold:.6f}, "
            f"reward_mode={stage1_reward_mode})"
        )
        rl_evaluator = RLEvaluatorWrapper(
            workflow, online_reward_split, stage1_kl_temperature
        )

        env = TransformerOptEnv(
            workflow.total_layers,
            base_tot_c,
            baseline_metrics,
            rl_evaluator,
            kl_threshold=stage1_kl_threshold,
            kl_temperature=stage1_kl_temperature,
            prob_tolerance=stage1_prob_tolerance,
            num_metrics=workflow.get_num_metrics(),
            reward_mode=stage1_reward_mode,
        )

        _stage1_model_type = (
            "bert-large" if int(workflow.total_layers) == 24
            else "bert-base" if int(workflow.total_layers) == 12
            else f"layers-{int(workflow.total_layers)}"
        )
        _stage1_run_source = (
            workflow.run_output_dir
            or os.path.dirname(workflow.stage1_step_info_file)
            or f"{_stage1_model_type}-{workflow.data_path}"
        )
        try:
            _stage1_run_id_base = os.path.relpath(_stage1_run_source, os.getcwd())
        except ValueError:
            _stage1_run_id_base = str(_stage1_run_source)
        _stage1_resume_ckpt_path = workflow._get_stage1_resume_checkpoint_path()
        _stage1_resume_metadata = None
        if _stage1_resume_ckpt_path:
            _stage1_resume_metadata = torch.load(
                _stage1_resume_ckpt_path,
                map_location="cpu",
                weights_only=False,
            )
        _stage1_resume_run_id = (
            _stage1_resume_metadata.get("structured_run_id")
            if isinstance(_stage1_resume_metadata, dict)
            else None
        )
        _stage1_run_id = (
            str(_stage1_resume_run_id)
            if _stage1_resume_run_id
            else make_unique_run_id(_stage1_run_id_base)
        )
        stage1_data_writer = RLDataPointWriter(
            root_dir=os.path.join(
                os.path.dirname(workflow.stage1_step_info_file),
                "records",
            ),
            run_id=_stage1_run_id,
            stage="stage1",
            model_type=_stage1_model_type,
            dataset=str(workflow.data_path),
        )
        stage1_data_writer.write_manifest({
            "source_run_output_dir": workflow.run_output_dir,
            "source_data_run_id_base": _stage1_run_id_base,
            "stage1_step_info_file": workflow.stage1_step_info_file,
            "total_layers": int(workflow.total_layers),
            "search_algorithm": workflow.search_algorithm,
            "dataset_protocol_hash": workflow.dataset_protocol_hash,
            "rl_algo": "ppo",
            "stage1_episodes_requested": int(workflow.stage1_rl_episode_limit),
            "termination": "maximum_episodes",
            "ppo_update_interval": int(stage1_config.PPO_UPDATE_INTERVAL),
            "ppo_lr_initial": float(workflow.stage1_ppo_lr_initial),
            "stage1_rl_devices": workflow.stage1_rl_devices,
            "random_seed": int(getattr(workflow, "random_seed", 42)),
            "baseline": {
                "loss": float(base_loss),
                "metric1": float(base_p),
                "metric2": float(base_s),
                "cost_reference": float(base_tot_c),
                "gelu": np.asarray(base_gelu, dtype=int).tolist(),
                "softmax": np.asarray(base_softmax, dtype=int).tolist(),
            },
            "constraints": {
                "mode": "output_temperature_kl",
                "calib_split": str(online_reward_split),
                "calib_size": int(getattr(workflow, "stage1_calib_size", stage1_config.STAGE1_CALIB_SIZE)),
                "kl_temperature": float(stage1_kl_temperature),
                "prob_deviation_tolerance": float(stage1_prob_tolerance),
                "kl_threshold": float(stage1_kl_threshold),
                "kl_threshold_mode": str(stage1_kl_threshold_mode),
                "all_deg4_reference_kl": all4_ref_kl,
            },
            "cost_reference": {
                "gelu": np.asarray(cost_ref_gelu, dtype=int).tolist(),
                "softmax": np.asarray(cost_ref_softmax, dtype=int).tolist(),
            },
            "action_space": {
                "gelu_map": stage1_config.GELU_MAP,
                "num_gelu_actions": int(stage1_config.NUM_GELU_ACTIONS),
                "fixed_softmax_degree": int(stage1_config.FIXED_SOFTMAX_DEGREE),
            },
            "ppo": {
                "optimizer": "AdamW",
                "adam_eps": float(stage1_config.PPO_ADAM_EPS),
                "weight_decay": float(stage1_config.PPO_WEIGHT_DECAY),
                "gamma": float(stage1_config.PPO_GAMMA),
                "gae_lambda": float(stage1_config.PPO_LAMBDA),
                "entropy_start": float(stage1_config.PPO_ENTROPY_START),
                "entropy_end": float(stage1_config.PPO_ENTROPY_END),
                "kl_mode": "exact_analytical",
                "reward_mode": str(stage1_reward_mode),
            },
        })
        workflow.log(
            f"  [data-points] Stage-1 structured RL data → {stage1_data_writer.run_dir}"
        )

        _stage1_tracker_config = {
            "stage": "stage1",
            "model_type": _stage1_model_type,
            "dataset": str(workflow.data_path),
            "total_layers": int(workflow.total_layers),
            "episodes": int(workflow.stage1_rl_episode_limit),
            "ppo_update_interval": int(stage1_config.PPO_UPDATE_INTERVAL),
            "lr": float(workflow.stage1_ppo_lr_initial),
            "optimizer": "AdamW",
            "adam_eps": float(stage1_config.PPO_ADAM_EPS),
            "weight_decay": float(stage1_config.PPO_WEIGHT_DECAY),
            "gamma": float(stage1_config.PPO_GAMMA),
            "gae_lambda": float(stage1_config.PPO_LAMBDA),
            "entropy_start": float(stage1_config.PPO_ENTROPY_START),
            "entropy_end": float(stage1_config.PPO_ENTROPY_END),
            "kl_target": float(stage1_config.GTRXL_KL_TARGET),
            "calib_split": str(online_reward_split),
            "calib_size": int(getattr(workflow, "stage1_calib_size", stage1_config.STAGE1_CALIB_SIZE)),
            "kl_temperature": float(stage1_kl_temperature),
            "prob_tolerance": float(stage1_prob_tolerance),
            "output_kl_threshold": float(stage1_kl_threshold),
            "reward_mode": str(stage1_reward_mode),
            "random_seed": int(getattr(workflow, "random_seed", 42)),
        }
        if is_safe_lagrangian:
            _stage1_tracker_config.update({
                "lagrange_lambda_init": float(stage1_config.SAFE_LAGRANGIAN_LAMBDA_INIT),
                "lagrange_lambda_max": float(stage1_config.SAFE_LAGRANGIAN_LAMBDA_MAX),
                "lagrange_ki": float(stage1_config.SAFE_LAGRANGIAN_KI),
                "lagrange_kp": float(stage1_config.SAFE_LAGRANGIAN_KP),
                "cost_quad_rho": float(stage1_config.SAFE_LAGRANGIAN_COST_QUAD_RHO),
            })
        wandb_logger = Stage1WandbLogger(
            project=str(getattr(workflow, "wandb_project", "") or ""),
            run_name=str(getattr(workflow, "wandb_run_name", "") or ""),
            mode=str(getattr(workflow, "wandb_mode", "") or ""),
            run_id=_stage1_run_id,
            run_dir=os.path.dirname(workflow.stage1_step_info_file),
            config=_stage1_tracker_config,
            log_fn=workflow.log,
        )
        swanlab_logger = Stage1SwanLabLogger(
            project=str(getattr(workflow, "swanlab_project", "") or ""),
            run_name=str(getattr(workflow, "swanlab_run_name", "") or ""),
            mode=str(getattr(workflow, "swanlab_mode", "") or ""),
            run_dir=os.path.dirname(workflow.stage1_step_info_file),
            config=_stage1_tracker_config,
            log_fn=workflow.log,
        )

        _stage1_parallel_runner = stage1_training._build_stage1_parallel_runner(
            workflow,
            baseline_metrics=baseline_metrics,
            base_tot_c=base_tot_c,
            kl_threshold=stage1_kl_threshold,
            kl_temperature=stage1_kl_temperature,
            prob_tolerance=stage1_prob_tolerance,
            eval_split_name=online_reward_split,
            reward_mode=stage1_reward_mode,
        )
        if _stage1_parallel_runner is not None:
            workflow.log(
                f"  [multi-gpu] Stage-1 rollout enabled: "
                f"workers={_stage1_parallel_runner.num_workers} "
                f"devices={[str(w.device) for w in _stage1_parallel_runner.workers]} "
                f"episodes_per_worker={stage1_config.PPO_UPDATE_INTERVAL // _stage1_parallel_runner.num_workers}"
            )
        _stage1_parallel_stash = deque()
        _stage1_parallel_window_t0 = None
        _stage1_parallel_window_idx = None
        _stage1_parallel_collect_seconds = 0.0
        _stage1_parallel_model_forward_seconds = 0.0
        _stage1_parallel_model_forward_calls = 0
        _stage1_parallel_replay_seconds = 0.0

        buffer = RecurrentRolloutBuffer()


        best_reward = float('-inf')
        best_cost = float('inf')
        window_best_reward = float('-inf')
        window_best_cost = float('inf')
        window_best_config = None
        window_feasible_count = 0
        window_episode_count = 0

        workflow.total_episodes = workflow.stage1_rl_episode_limit or stage1_config.PPO_MAX_EPISODES
        workflow._reset_runtime_ppo_state()

        def _build_ev_runtime_state():
            state = {
                "current_episode": int(workflow.current_episode),
                "stage1_reward_mode": str(stage1_reward_mode),
                "return_normalizer_mean": float(workflow.return_normalizer.mean),
                "return_normalizer_var": float(workflow.return_normalizer.var),
                "return_normalizer_count": float(workflow.return_normalizer.count),
            }
            if is_safe_lagrangian:
                _cn = getattr(workflow, "cost_return_normalizer", None)
                if _cn is not None:
                    state["cost_return_normalizer_mean"] = float(_cn.mean)
                    state["cost_return_normalizer_var"] = float(_cn.var)
                    state["cost_return_normalizer_count"] = float(_cn.count)
                state["lagrange_integral"] = float(
                    getattr(
                        workflow,
                        "lagrange_integral",
                        stage1_config.SAFE_LAGRANGIAN_LAMBDA_INIT,
                    )
                )
                state["lagrange_lambda"] = float(
                    getattr(
                        workflow,
                        "lagrange_lambda",
                        stage1_config.SAFE_LAGRANGIAN_LAMBDA_INIT,
                    )
                )
            return state


        from rfr.search.rl.stage1.checkpoint import (
            save_stage1_rl_checkpoint,
            load_stage1_rl_checkpoint,
            STAGE1_CHECKPOINT_FILENAME,
        )
        stage1_checkpoint_path = os.path.join(
            os.path.dirname(workflow.stage1_step_info_file),
            STAGE1_CHECKPOINT_FILENAME,
        )

        stage1_stop_flag_path = os.path.join(
            os.path.dirname(workflow.stage1_step_info_file),
            NOISE_STAGE_STOP_FLAG_FILENAME,
        )
        reset_graceful_stop_state()
        consume_stop_flag_file(stage1_stop_flag_path)
        install_graceful_stop_handler(log_fn=workflow.log)
        workflow.log(
            f"  [优雅停止] 训练期间可按 Ctrl+C 或创建 {stage1_stop_flag_path} "
            f"触发安全停止（在下一回合边界保存 checkpoint 后退出）。"
        )
        stage1_resume_start_episode = 0
        _stage1_cuda_rng_role_registry = None
        if _stage1_resume_ckpt_path:
            _log_rounded_box(
                workflow.log,
                [
                    "断点续训（Resume Stage-1 from checkpoint）",
                    f"加载: {_stage1_resume_ckpt_path}",
                ],
            )


            ckpt = load_stage1_rl_checkpoint(
                _stage1_resume_ckpt_path,
                gtrxl_net,
                optimizer,
                device=workflow.device,
                expected_dataset_protocol_hash=workflow.dataset_protocol_hash,
                expected_reward_mode=stage1_reward_mode,
            )
            _stage1_cuda_rng_role_registry = list(
                ckpt.get("cuda_rng_state_by_role") or ()
            )
            _checkpoint_run_id = ckpt.get("structured_run_id")
            if (
                _checkpoint_run_id is not None
                and str(_checkpoint_run_id) != stage1_data_writer.run_id
            ):
                raise RuntimeError(
                    "Stage-1 checkpoint structured run-id mismatch: "
                    f"{_checkpoint_run_id!r} != {stage1_data_writer.run_id!r}"
                )
            stage1_data_writer.recover_jsonl_files(
                ckpt.get("structured_jsonl_sizes")
            )
            del _stage1_resume_metadata
            stage1_resume_start_episode = int(ckpt["completed_episodes"])
            gtrxl_ppo_update_count = int(ckpt["gtrxl_ppo_update_count"])
            episode_rewards = list(ckpt["episode_rewards"])
            episode_losses = list(ckpt["episode_losses"])
            episode_metric1s = list(ckpt["episode_metric1s"])
            episode_metric2s = list(ckpt["episode_metric2s"])
            episode_output_kls = list(ckpt.get("episode_output_kls", []))
            episode_entropies = list(ckpt["episode_entropies"])
            best_reward = float(ckpt["best_reward"])
            best_cost = float(ckpt["best_cost"])
            best_config = ckpt.get("best_config")
            if isinstance(best_config, Mapping) and isinstance(best_config.get("evaluation"), Mapping):
                best_output_kl = float(best_config["evaluation"].get("output_kl", float("inf")))
            search_best_config = None
            global_best_config = None
            window_best_reward = float(ckpt.get("window_best_reward", float('-inf')))
            window_best_cost = float(ckpt.get("window_best_cost", float('inf')))
            window_best_config = ckpt.get("window_best_config")
            stage1_prev_avg_reward[0] = ckpt.get("stage1_prev_avg_reward")
            stage1_warnings = list(ckpt.get("stage1_warnings", []))
            _ev_rt = ckpt.get("ev_runtime_state", {})
            workflow.current_episode = int(_ev_rt.get("current_episode", stage1_resume_start_episode))

            if "return_normalizer_mean" in _ev_rt:
                workflow.return_normalizer.mean = float(_ev_rt["return_normalizer_mean"])
                workflow.return_normalizer.var = float(_ev_rt["return_normalizer_var"])
                workflow.return_normalizer.count = float(_ev_rt["return_normalizer_count"])
            if is_safe_lagrangian:
                if "cost_return_normalizer_mean" in _ev_rt and getattr(workflow, "cost_return_normalizer", None) is not None:
                    workflow.cost_return_normalizer.mean = float(_ev_rt["cost_return_normalizer_mean"])
                    workflow.cost_return_normalizer.var = float(_ev_rt["cost_return_normalizer_var"])
                    workflow.cost_return_normalizer.count = float(_ev_rt["cost_return_normalizer_count"])
                if "lagrange_integral" in _ev_rt:
                    workflow.lagrange_integral = float(_ev_rt["lagrange_integral"])
                if "lagrange_lambda" in _ev_rt:
                    workflow.lagrange_lambda = float(_ev_rt["lagrange_lambda"])
            workflow.log(
                f"  已恢复至回合 {stage1_resume_start_episode}，"
                f"将从回合 {stage1_resume_start_episode + 1} "
                f"继续训练至 {workflow.stage1_rl_episodes}"
            )
            if (
                workflow.stage1_rl_episode_limit is not None
                and stage1_resume_start_episode >= workflow.stage1_rl_episode_limit
            ):
                workflow.log(
                    f"  ⚠ checkpoint 已完成 {stage1_resume_start_episode} 回合，"
                    f"目标回合数 {workflow.stage1_rl_episode_limit} 无需追加训练。"
                )

        _stage1_rl_t0 = time.time()
        stage1_completed_episodes = int(stage1_resume_start_episode)
        stage1_stop_reason = "max_episodes"
        _stage1_episode_iter = range(
            stage1_resume_start_episode, workflow.stage1_rl_episode_limit,
        )
        try:
          for episode in _stage1_episode_iter:

            current_lr, current_entropy = workflow.update_hyperparameters(optimizer, episode)

            if _stage1_parallel_runner is not None:
                if not _stage1_parallel_stash:
                    _window_idx_for_runner = episode // stage1_config.PPO_UPDATE_INTERVAL
                    _remaining_total = workflow.stage1_rl_episode_limit - episode
                    _window_size = min(stage1_config.PPO_UPDATE_INTERVAL, _remaining_total)
                    _stage1_parallel_window_t0 = time.time()
                    _stage1_parallel_window_idx = _window_idx_for_runner
                    _stage1_parallel_replay_seconds = 0.0
                    _stage1_parallel_collect_t0 = time.time()

                    _rollouts = _stage1_parallel_runner.run_window(
                        gtrxl_net=gtrxl_net,
                        total_episodes=_window_size,
                        window_idx=_window_idx_for_runner,
                        base_seed=int(getattr(workflow, "random_seed", 42)),
                    )
                    _stage1_parallel_collect_seconds = (
                        time.time() - _stage1_parallel_collect_t0
                    )
                    _stage1_parallel_stash.extend(_rollouts)
                    from rfr.search.rl.stage1.parallel_runner import format_diagnostics_line

                    if _stage1_parallel_runner.last_diagnostics is not None:
                        _stage1_parallel_model_forward_seconds = float(
                            _stage1_parallel_runner.last_diagnostics.model_forward_seconds
                        )
                        _stage1_parallel_model_forward_calls = int(
                            _stage1_parallel_runner.last_diagnostics.model_forward_calls
                        )
                        workflow.log(
                            "  " + format_diagnostics_line(
                                _stage1_parallel_runner.last_diagnostics
                            )
                        )
                    workflow.log(
                        f"  [stage1-rollout] window={_window_idx_for_runner} collected "
                        f"{len(_rollouts)} episodes across "
                        f"{_stage1_parallel_runner.num_workers} workers"
                    )
                    _shared_eval_cache = getattr(
                        workflow, "_stage1_worker_fidelity_cache", None
                    )
                    if _shared_eval_cache is not None:
                        workflow.log(
                            f"  [stage1-rollout] window={_window_idx_for_runner} "
                            + _shared_eval_cache.stats_line()
                        )
                rollout = _stage1_parallel_stash.popleft()
                _stage1_parallel_replay_t0 = time.time()
                buffer.append_rollout(rollout)
                _stage1_parallel_replay_seconds += (
                    time.time() - _stage1_parallel_replay_t0
                )
            else:
                rollout = stage1_training.collect_stage1_episode(
                    env=env,
                    policy=gtrxl_net,
                    device=workflow.device,
                    total_layers=workflow.total_layers,
                )
                buffer.append_rollout(rollout)

            episode_reward = float(rollout.episode_reward)
            episode_rewards.append(episode_reward)
            stage1_completed_episodes = episode + 1

            _episode_metrics = (
                dict(rollout.final_config_metrics)
                if rollout.final_config_metrics is not None
                else {
                    "loss": base_loss,
                    "metric1": base_p,
                    "metric2": base_s,
                    "output_kl": float(getattr(rollout, "episode_output_kl", 0.0)),
                    "pinsker_bound": stage1_config.pinsker_prob_bound(
                        float(getattr(rollout, "episode_output_kl", 0.0))
                    ),
                    "cost": float(rollout.episode_cost),
                }
            )
            _episode_output_kl = float(
                _episode_metrics.get("output_kl", getattr(rollout, "episode_output_kl", 0.0))
            )
            _episode_pinsker_bound = float(
                _episode_metrics.get(
                    "pinsker_bound",
                    stage1_config.pinsker_prob_bound(_episode_output_kl),
                )
            )
            episode_losses.append(float(_episode_metrics["loss"]))
            episode_metric1s.append(float(_episode_metrics["metric1"]))
            episode_metric2s.append(float(_episode_metrics["metric2"]))
            episode_output_kls.append(_episode_output_kl)

            _episode_feasible = bool(rollout.feasible)
            window_episode_count += 1
            if _episode_feasible:
                window_feasible_count += 1

            final_config = {
                'gelu': np.array(rollout.gelu_config, dtype=int),
                'softmax': np.array(rollout.softmax_config, dtype=int),
                'cost': float(rollout.episode_cost),
                'reward': episode_reward,
                'feasible': _episode_feasible,
                'selection_status': 'selected' if _episode_feasible else 'infeasible',
                'evaluation': {
                    'loss': float(_episode_metrics["loss"]),
                    'metric1': float(_episode_metrics["metric1"]),
                    'metric2': float(_episode_metrics["metric2"]),
                    'output_kl': _episode_output_kl,
                    'pinsker_bound': _episode_pinsker_bound,
                    'kl_temperature': float(stage1_kl_temperature),
                    'kl_threshold': float(stage1_kl_threshold),
                    'cost': float(rollout.episode_cost),
                },
                'dataset_protocol_hash': workflow.dataset_protocol_hash,
            }

            if episode_reward > window_best_reward:
                window_best_reward = episode_reward
                window_best_cost = float(rollout.episode_cost)
                window_best_config = {
                    'gelu': np.array(rollout.gelu_config, dtype=int),
                    'softmax': np.array(rollout.softmax_config, dtype=int),
                    'cost': float(rollout.episode_cost),
                    'reward': episode_reward,
                    'feasible': _episode_feasible,
                    'selection_status': 'selected' if _episode_feasible else 'infeasible',
                    'evaluation': dict(final_config['evaluation']),
                    'dataset_protocol_hash': workflow.dataset_protocol_hash,
                }

            _prev_best_feasible = (
                bool(best_config.get("feasible", False))
                if best_config is not None else False
            )
            if _episode_feasible:
                if not _prev_best_feasible:
                    _stage1_is_new_best = True
                elif float(rollout.episode_cost) < best_cost - 1e-8:
                    _stage1_is_new_best = True
                elif (
                    abs(float(rollout.episode_cost) - best_cost) <= 1e-8
                    and _episode_output_kl < best_output_kl - 1e-12
                ):
                    _stage1_is_new_best = True
                else:
                    _stage1_is_new_best = False
            else:
                _stage1_is_new_best = bool(
                    (not _prev_best_feasible)
                    and (
                        _episode_output_kl < best_output_kl - 1e-12
                        or (
                            abs(_episode_output_kl - best_output_kl) <= 1e-12
                            and float(rollout.episode_cost) < best_cost - 1e-8
                        )
                    )
                )
            if _stage1_is_new_best:
                best_reward = episode_reward
                best_cost = float(rollout.episode_cost)
                best_output_kl = _episode_output_kl
                best_config = final_config.copy()
                workflow.log(
                    f"  回合（Episode） {episode+1}: 新最优！（New Best!） "
                    f"奖励={episode_reward:.4f}, 成本={float(rollout.episode_cost):.2f}, "
                    f"KL(T={stage1_kl_temperature:g})={_episode_output_kl:.6f} "
                    f"(Pinsker<={_episode_pinsker_bound*100:.2f}%), 可行={_episode_feasible}"
                )
                workflow.log(f"    GELU配置: {rollout.gelu_config}")
                workflow.log(f"    Softmax配置: {rollout.softmax_config}")

            stage1_data_writer.write_episode({
                "episode": int(episode + 1),
                "episode_zero_based": int(episode),
                "split": online_reward_split,
                "dataset_protocol_hash": workflow.dataset_protocol_hash,
                "reward": float(episode_reward),
                "loss": float(_episode_metrics["loss"]),
                "metric1": float(_episode_metrics["metric1"]),
                "metric2": float(_episode_metrics["metric2"]),
                "output_kl": float(_episode_output_kl),
                "pinsker_bound": float(_episode_pinsker_bound),
                "cost_signal": (
                    float(getattr(rollout, "episode_cost_signal", 0.0))
                    if is_safe_lagrangian else None
                ),
                "cost": float(rollout.episode_cost),
                "feasible": bool(_episode_feasible),
                "gelu": [int(x) for x in rollout.gelu_config],
                "softmax": [int(x) for x in rollout.softmax_config],
                "current_lr": float(current_lr),
                "current_entropy_coef": float(current_entropy),
                "is_new_best": _stage1_is_new_best,
                "best_reward_so_far": float(best_reward),
                "best_cost_so_far": float(best_cost),
                "best_output_kl_so_far": (
                    float(best_output_kl) if math.isfinite(best_output_kl) else None
                ),
                "best_gelu_so_far": (
                    np.asarray(best_config["gelu"], dtype=int).tolist()
                    if best_config is not None else None
                ),
                "best_softmax_so_far": (
                    np.asarray(best_config["softmax"], dtype=int).tolist()
                    if best_config is not None else None
                ),
            })


            if (episode + 1) % stage1_config.PPO_UPDATE_INTERVAL == 0:
                _stage1_ppo_update_t0 = time.time()
                try:
                    policy_loss, value_loss, entropy, update_metrics = (
                        stage1_training.ppo_update_gtrxl(
                            workflow,
                            gtrxl_net,
                            optimizer,
                            buffer,
                            workflow.device,
                            entropy_coef=current_entropy,
                            ppo_update_step=gtrxl_ppo_update_count,
                        )
                    )
                except ElasticGPUFailure:
                    raise
                except Exception as exc:
                    if not is_recoverable_gpu_failure(exc):
                        raise
                    raise ElasticGPUFailure(
                        device=workflow.device,
                        role="learner-primary",
                        operation="stage1_ppo_update",
                        cause=exc,
                    ) from exc
                _stage1_ppo_update_seconds = time.time() - _stage1_ppo_update_t0
                gtrxl_ppo_update_count += 1
                buffer.clear()
                episode_entropies.append(entropy)
                _stage1_parallel_update_payload = None
                if (
                        _stage1_parallel_runner is not None
                        and _stage1_parallel_window_t0 is not None
                        and _stage1_parallel_window_idx is not None):
                    _diag = _stage1_parallel_runner.last_diagnostics
                    _stage1_parallel_total_seconds = (
                        time.time() - _stage1_parallel_window_t0
                    )
                    _stage1_parallel_window_episodes = (
                        int(sum(_diag.per_worker_episode_counts))
                        if _diag is not None
                        else stage1_config.PPO_UPDATE_INTERVAL
                    )
                    _stage1_parallel_known_seconds = (
                        _stage1_parallel_collect_seconds
                        + _stage1_parallel_replay_seconds
                        + _stage1_ppo_update_seconds
                    )
                    _stage1_parallel_other_seconds = max(
                        0.0,
                        _stage1_parallel_total_seconds - _stage1_parallel_known_seconds,
                    )
                    _stage1_parallel_ep_per_hour = (
                        _stage1_parallel_window_episodes
                        / max(_stage1_parallel_total_seconds, 1e-9)
                        * 3600.0
                    )
                    _stage1_parallel_update_payload = {
                        "window": int(_stage1_parallel_window_idx),
                        "episodes": int(_stage1_parallel_window_episodes),
                        "total_seconds": float(_stage1_parallel_total_seconds),
                        "collect_seconds": float(_stage1_parallel_collect_seconds),
                        "model_forward_seconds": float(_stage1_parallel_model_forward_seconds),
                        "model_forward_calls": int(_stage1_parallel_model_forward_calls),
                        "replay_seconds": float(_stage1_parallel_replay_seconds),
                        "ppo_update_seconds": float(_stage1_ppo_update_seconds),
                        "other_seconds": float(_stage1_parallel_other_seconds),
                        "throughput_ep_per_hour": float(_stage1_parallel_ep_per_hour),
                    }
                    if _diag is not None:
                        _stage1_parallel_update_payload["worker_seconds"] = list(_diag.per_worker_seconds)
                        _stage1_parallel_update_payload["worker_episode_counts"] = list(_diag.per_worker_episode_counts)
                        _stage1_parallel_update_payload["devices"] = list(_diag.devices)
                        _stage1_parallel_update_payload["speedup_vs_sequential"] = float(_diag.speedup_vs_sequential)
                    workflow.log(
                        "  [stage1-rollout-total] "
                        f"window={_stage1_parallel_window_idx} "
                        f"episodes={_stage1_parallel_window_episodes} "
                        f"total={_stage1_parallel_total_seconds:.3f}s "
                        f"collect={_stage1_parallel_collect_seconds:.3f}s "
                        f"model_forward={_stage1_parallel_model_forward_seconds:.3f}s "
                        f"replay={_stage1_parallel_replay_seconds:.3f}s "
                        f"ppo_update={_stage1_ppo_update_seconds:.3f}s "
                        f"other={_stage1_parallel_other_seconds:.3f}s "
                        f"throughput={_stage1_parallel_ep_per_hour:.1f}ep/h"
                    )
                    _stage1_parallel_window_t0 = None
                    _stage1_parallel_window_idx = None
                    _stage1_parallel_collect_seconds = 0.0
                    _stage1_parallel_model_forward_seconds = 0.0
                    _stage1_parallel_model_forward_calls = 0
                    _stage1_parallel_replay_seconds = 0.0

                win_slice = slice(-stage1_config.PPO_UPDATE_INTERVAL, None)
                avg_reward = float(np.mean(episode_rewards[win_slice]))
                avg_loss = float(np.mean(episode_losses[win_slice]))
                avg_m1 = float(np.mean(episode_metric1s[win_slice]))
                avg_m2 = float(np.mean(episode_metric2s[win_slice]))
                avg_output_kl = (
                    float(np.mean(episode_output_kls[win_slice]))
                    if episode_output_kls else 0.0
                )
                avg_pinsker_bound = stage1_config.pinsker_prob_bound(avg_output_kl)
                window_feasible_rate = float(window_feasible_count) / float(max(1, window_episode_count))
                window_feasible_count = 0
                window_episode_count = 0

                _active_cache = (
                    getattr(workflow, "_stage1_worker_fidelity_cache", None)
                    if _stage1_parallel_runner is not None
                    else getattr(workflow, "_stage1_fidelity_cache", None)
                )
                if _active_cache is None:
                    _active_cache = getattr(workflow, "_eval_cache", None)
                _cache_hit_rate = None
                if _active_cache is not None:
                    _hits = float(getattr(_active_cache, "hits", 0))
                    _misses = float(getattr(_active_cache, "misses", 0))
                    if (_hits + _misses) > 0:
                        _cache_hit_rate = _hits / (_hits + _misses)

                stage1_data_writer.write_ppo_update({
                    "update": int(gtrxl_ppo_update_count),
                    "episode": int(episode + 1),
                    "policy_loss": float(policy_loss),
                    "value_loss": float(value_loss),
                    "entropy": float(entropy),
                    "exact_kl": float(update_metrics["exact_kl"]),
                    "kl_early_stop": bool(update_metrics["kl_early_stop"]),
                    "clip_fraction": float(update_metrics["clip_fraction"]),
                    "explained_variance": float(update_metrics["explained_variance"]),
                    "n_epochs_ran": int(update_metrics["n_epochs_ran"]),
                    "avg_reward": avg_reward,
                    "avg_output_kl": avg_output_kl,
                    "avg_pinsker_bound": avg_pinsker_bound,
                    "window_feasible_rate": window_feasible_rate,
                    "current_lr": float(optimizer.param_groups[0]["lr"]),
                    "current_entropy_coef": float(current_entropy),
                    "best_reward_so_far": float(best_reward),
                    "best_cost_so_far": float(best_cost),
                    "best_output_kl_so_far": (
                        float(best_output_kl) if math.isfinite(best_output_kl) else None
                    ),
                    "reward_mode": str(stage1_reward_mode),
                    "cost_value_loss": (
                        float(update_metrics["cost_value_loss"])
                        if "cost_value_loss" in update_metrics else None
                    ),
                    "cost_explained_variance": (
                        float(update_metrics["cost_explained_variance"])
                        if "cost_explained_variance" in update_metrics else None
                    ),
                    "lagrange_lambda": (
                        float(update_metrics["lagrange_lambda"])
                        if "lagrange_lambda" in update_metrics else None
                    ),
                    "lagrange_integral": (
                        float(update_metrics["lagrange_integral"])
                        if "lagrange_integral" in update_metrics else None
                    ),
                    "mean_cost_signal": (
                        float(update_metrics["mean_cost_signal"])
                        if "mean_cost_signal" in update_metrics else None
                    ),
                    "buffer_episodes": int(stage1_config.PPO_UPDATE_INTERVAL),
                    "parallel": _stage1_parallel_update_payload,
                })
                _stage1_tracker_metrics = {
                    "stage1/episode": int(episode + 1),
                    "stage1/update": int(gtrxl_ppo_update_count),
                    "stage1/avg_reward": avg_reward,
                    "stage1/avg_output_kl": avg_output_kl,
                    "stage1/avg_pinsker_bound": avg_pinsker_bound,
                    "stage1/output_kl_threshold": float(stage1_kl_threshold),
                    "stage1/avg_loss": avg_loss,
                    "stage1/avg_metric1": avg_m1,
                    "stage1/avg_metric2": avg_m2,
                    "stage1/window_feasible_rate": window_feasible_rate,
                    "stage1/best_reward": float(best_reward),
                    "stage1/best_cost": (
                        float(best_cost) if math.isfinite(best_cost) else None
                    ),
                    "stage1/best_output_kl": (
                        float(best_output_kl) if math.isfinite(best_output_kl) else None
                    ),
                    "stage1/best_feasible": bool(
                        best_config.get("feasible", False)
                        if best_config is not None else False
                    ),
                    "stage1/policy_loss": float(policy_loss),
                    "stage1/value_loss": float(value_loss),
                    "stage1/entropy": float(entropy),
                    "stage1/exact_kl": float(update_metrics["exact_kl"]),
                    "stage1/kl_early_stop": int(bool(update_metrics["kl_early_stop"])),
                    "stage1/clip_fraction": float(update_metrics["clip_fraction"]),
                    "stage1/explained_variance": float(update_metrics["explained_variance"]),
                    "stage1/lr": float(optimizer.param_groups[0]["lr"]),
                    "stage1/entropy_coef": float(current_entropy),
                    "stage1/cache_hit_rate": _cache_hit_rate,
                    "stage1/ppo_update_seconds": float(_stage1_ppo_update_seconds),
                }
                if is_safe_lagrangian:
                    _stage1_tracker_metrics.update({
                        "stage1/cost_value_loss": float(update_metrics["cost_value_loss"]),
                        "stage1/cost_explained_variance": float(update_metrics["cost_explained_variance"]),
                        "stage1/lagrange_lambda": float(update_metrics["lagrange_lambda"]),
                        "stage1/lagrange_integral": float(update_metrics["lagrange_integral"]),
                        "stage1/avg_cost_signal": float(update_metrics["mean_cost_signal"]),
                    })
                wandb_logger.log(_stage1_tracker_metrics, step=int(episode + 1))
                swanlab_logger.log(_stage1_tracker_metrics, step=int(episode + 1))
                _update_box_lines = [
                    f"回合（Episode） {episode + 1}",
                    (
                        f"平均奖励: {avg_reward:.4f}, 可行率: {window_feasible_rate:.1%}, "
                        f"输出KL(T={stage1_kl_temperature:g}): {avg_output_kl:.6f} "
                        f"(上限 {stage1_kl_threshold:.6f}), 价值损失: {value_loss:.4f}"
                    ),
                    (
                        f"[PPO] 熵: {entropy:.4f}, Exact-KL: {update_metrics['exact_kl']:.5f}, "
                        f"Clip: {update_metrics['clip_fraction']:.3f}, "
                        f"EV: {update_metrics['explained_variance']:.3f}, "
                        f"LR: {optimizer.param_groups[0]['lr']:.6f}, 熵系数: {current_entropy:.6f}, "
                        f"更新: #{gtrxl_ppo_update_count}"
                    ),
                ]
                if is_safe_lagrangian:
                    _update_box_lines.append(
                        f"[Safe-Lag] lambda: {update_metrics['lagrange_lambda']:.4f} "
                        f"(I={update_metrics['lagrange_integral']:.4f}), "
                        f"平均安全代价: {update_metrics['mean_cost_signal']:.4f}, "
                        f"Cost-VL: {update_metrics['cost_value_loss']:.4f}, "
                        f"Cost-EV: {update_metrics['cost_explained_variance']:.3f}"
                    )
                _log_rounded_box(workflow.log, _update_box_lines)


                _stage1_reached_episode_cap = (
                    workflow.stage1_rl_episode_limit is not None
                    and episode + 1 >= workflow.stage1_rl_episode_limit
                )
                if (gtrxl_ppo_update_count % NOISE_RL_PROGRESS_BOX_PPO_INTERVAL == 0
                        or _stage1_reached_episode_cap):
                    _s1_elapsed = time.time() - _stage1_rl_t0
                    _s1_done = episode + 1 - stage1_resume_start_episode
                    _s1_avg_ep = _s1_elapsed / max(_s1_done, 1)
                    _s1_best_lines = []
                    if best_config is not None:
                        _s1_best_lines.append(
                            f"Best: reward={best_config.get('reward', 0):.4f}  "
                            f"cost={best_config.get('cost', 0):.2f}  "
                            f"feasible={best_config.get('feasible', False)}"
                        )
                        _s1_best_lines.append(f"  GELU:    {list(best_config.get('gelu', []))}")
                        _s1_best_lines.append(f"  Softmax: {list(best_config.get('softmax', []))}")
                    else:
                        _s1_best_lines.append("Best: 尚未找到")
                    _s1_remain = workflow.stage1_rl_episode_limit - (episode + 1)
                    _s1_eta = _s1_avg_ep * _s1_remain
                    _s1_progress_title = (
                        f"Stage-1 RL 进度 · 回合 {episode + 1} / "
                        f"{workflow.stage1_rl_episode_limit}"
                    )
                    _s1_progress_lines = [
                        _progress_bar(episode + 1, workflow.stage1_rl_episode_limit),
                        *_s1_best_lines,
                        f"已用时: {_fmt_elapsed(_s1_elapsed)}  "
                        f"预计剩余: {_fmt_elapsed(_s1_eta)}  "
                        f"预计完成: {_fmt_eta_finish(_s1_eta)}  "
                        f"PPO 更新: {gtrxl_ppo_update_count} 次",
                    ]
                    _log_rounded_box(
                        workflow.log,
                        [
                            _s1_progress_title,
                            *_s1_progress_lines,
                        ],
                        indent="  ",
                    )

                if stage1_prev_avg_reward[0] is not None:
                    reward_drop = stage1_prev_avg_reward[0] - avg_reward
                    if reward_drop > stage1_config.REWARD_DROP_WARNING_THRESHOLD:
                        window_start_ep = episode + 1 - stage1_config.PPO_UPDATE_INTERVAL + 1
                        window_end_ep = episode + 1
                        warn_msg = {
                            "type": "阶段1奖励骤降",
                            "window": gtrxl_ppo_update_count,
                            "prev_avg": float(stage1_prev_avg_reward[0]),
                            "curr_avg": float(avg_reward),
                            "drop": float(reward_drop),
                            "threshold": float(stage1_config.REWARD_DROP_WARNING_THRESHOLD),
                            "episode_range": (window_start_ep, window_end_ep),
                        }
                        stage1_warnings.append(warn_msg)
                        workflow.log(
                            f"  ⚠ 警告: 平均奖励下降 {reward_drop:.4f} "
                            f"(阈值={stage1_config.REWARD_DROP_WARNING_THRESHOLD}), "
                            f"涉及回合 {window_start_ep}-{window_end_ep}"
                        )
                stage1_prev_avg_reward[0] = avg_reward

                window_best_reward = float('-inf')
                window_best_cost = float('inf')
                window_best_config = None

                _stage1_structured_jsonl_sizes = (
                    stage1_data_writer.committed_jsonl_sizes()
                )
                save_stage1_rl_checkpoint(
                    path=stage1_checkpoint_path,
                    gtrxl_net=gtrxl_net,
                    optimizer=optimizer,
                    episode=episode,
                    gtrxl_ppo_update_count=gtrxl_ppo_update_count,
                    episode_rewards=episode_rewards,
                    episode_losses=episode_losses,
                    episode_metric1s=episode_metric1s,
                    episode_metric2s=episode_metric2s,
                    episode_entropies=episode_entropies,
                    best_reward=best_reward,
                    best_cost=best_cost,
                    best_config=best_config,
                    search_best_config=search_best_config,
                    global_best_config=global_best_config,
                    window_best_reward=window_best_reward,
                    window_best_cost=window_best_cost,
                    window_best_config=window_best_config,
                    ev_runtime_state=_build_ev_runtime_state(),
                    stage1_prev_avg_reward=stage1_prev_avg_reward[0],
                    stage1_warnings=stage1_warnings,
                    dataset_protocol_hash=workflow.dataset_protocol_hash,
                    structured_run_id=stage1_data_writer.run_id,
                    structured_jsonl_sizes=_stage1_structured_jsonl_sizes,
                    cuda_rng_role_registry=_stage1_cuda_rng_role_registry,
                    episode_output_kls=episode_output_kls,
                )
                if not _stage1_reached_episode_cap:
                    if _stage1_parallel_runner is not None:
                        _deferred_gpu_failure = (
                            _stage1_parallel_runner.pop_deferred_gpu_failure()
                        )
                        if _deferred_gpu_failure is not None:
                            raise _deferred_gpu_failure
                    raise_if_elastic_gpu_restart_requested()
            if is_graceful_stop_requested(stage1_stop_flag_path):
                workflow.log(
                    f"\n  [优雅停止] 已检测到停止请求，正在保存 Stage-1 checkpoint "
                    f"(episode={episode + 1}) ..."
                )
                _stage1_structured_jsonl_sizes = (
                    stage1_data_writer.committed_jsonl_sizes()
                )
                save_stage1_rl_checkpoint(
                    path=stage1_checkpoint_path,
                    gtrxl_net=gtrxl_net,
                    optimizer=optimizer,
                    episode=episode,
                    gtrxl_ppo_update_count=gtrxl_ppo_update_count,
                    episode_rewards=episode_rewards,
                    episode_losses=episode_losses,
                    episode_metric1s=episode_metric1s,
                    episode_metric2s=episode_metric2s,
                    episode_entropies=episode_entropies,
                    best_reward=best_reward,
                    best_cost=best_cost,
                    best_config=best_config,
                    search_best_config=search_best_config,
                    global_best_config=global_best_config,
                    window_best_reward=window_best_reward,
                    window_best_cost=window_best_cost,
                    window_best_config=window_best_config,
                    ev_runtime_state=_build_ev_runtime_state(),
                    stage1_prev_avg_reward=stage1_prev_avg_reward[0],
                    stage1_warnings=stage1_warnings,
                    dataset_protocol_hash=workflow.dataset_protocol_hash,
                    structured_run_id=stage1_data_writer.run_id,
                    structured_jsonl_sizes=_stage1_structured_jsonl_sizes,
                    cuda_rng_role_registry=_stage1_cuda_rng_role_registry,
                    episode_output_kls=episode_output_kls,
                )
                consume_stop_flag_file(stage1_stop_flag_path)
                stage1_data_writer.write_summary({
                    "status": "stopped",
                    "stop_reason": "graceful_stop",
                    "completed_episodes": int(episode + 1),
                    "best_reward": float(best_reward),
                    "best_cost": float(best_cost),
                    "best_config": best_config,
                })
                stage1_data_writer.close()
                _stop_tracker_summary = {
                    "status": "stopped",
                    "completed_episodes": int(episode + 1),
                    "best_reward": float(best_reward),
                    "best_cost": (
                        float(best_cost) if math.isfinite(best_cost) else None
                    ),
                }
                wandb_logger.finish(_stop_tracker_summary)
                swanlab_logger.finish(_stop_tracker_summary)
                if workflow.run_output_dir:
                    update_persistent_metadata_stage(
                        workflow.run_output_dir, "stage1_search", "in_progress",
                        extra_fields={
                            "completed_episodes": episode + 1,
                            "total_episodes": int(workflow.stage1_rl_episode_limit),
                            "stopped_by": "graceful_stop",
                        },
                    )
                workflow.log(
                    f"  [优雅停止] checkpoint 已写入 → {stage1_checkpoint_path}\n"
                    f"  下次用相同参数直接运行即可自动续训练（rl/ga 持久化目录），"
                    f"或使用 --resume-from 指向本 run 目录（general-rl）。"
                )
                uninstall_graceful_stop_handler()
                raise SystemExit(0)
        finally:
            _final_tracker_summary = {
                "completed_episodes": int(stage1_completed_episodes),
                "best_reward": float(best_reward),
                "best_cost": (
                    float(best_cost) if math.isfinite(best_cost) else None
                ),
                "best_feasible": bool(
                    best_config.get("feasible", False)
                    if best_config is not None else False
                ),
            }
            if wandb_logger.enabled:
                wandb_logger.finish(_final_tracker_summary)
            if swanlab_logger.enabled:
                swanlab_logger.finish(_final_tracker_summary)

        if stage1_warnings:
            _write_warning_report(stage1_warning_file, stage1_warnings, stage_label="阶段1（Stage-1 RL）")
            workflow.log(f"  ⚠ 共检测到 {len(stage1_warnings)} 次奖励骤降警告，详见: {stage1_warning_file}")


        _s1_final_ep = max(stage1_completed_episodes - 1, stage1_resume_start_episode - 1)
        if stage1_completed_episodes > stage1_resume_start_episode:
            _stage1_structured_jsonl_sizes = (
                stage1_data_writer.committed_jsonl_sizes()
            )
            save_stage1_rl_checkpoint(
                path=stage1_checkpoint_path,
                gtrxl_net=gtrxl_net,
                optimizer=optimizer,
                episode=_s1_final_ep,
                gtrxl_ppo_update_count=gtrxl_ppo_update_count,
                episode_rewards=episode_rewards,
                episode_losses=episode_losses,
                episode_metric1s=episode_metric1s,
                episode_metric2s=episode_metric2s,
                episode_entropies=episode_entropies,
                best_reward=best_reward,
                best_cost=best_cost,
                best_config=best_config,
                search_best_config=search_best_config,
                global_best_config=global_best_config,
                window_best_reward=window_best_reward,
                window_best_cost=window_best_cost,
                window_best_config=window_best_config,
                ev_runtime_state=_build_ev_runtime_state(),
                stage1_prev_avg_reward=stage1_prev_avg_reward[0],
                stage1_warnings=stage1_warnings,
                dataset_protocol_hash=workflow.dataset_protocol_hash,
                structured_run_id=stage1_data_writer.run_id,
                structured_jsonl_sizes=_stage1_structured_jsonl_sizes,
                cuda_rng_role_registry=_stage1_cuda_rng_role_registry,
                episode_output_kls=episode_output_kls,
            )
            workflow.log(f"  [完成] Stage-1 最终 checkpoint 已保存 → {stage1_checkpoint_path}")
        if workflow.run_output_dir:
            update_persistent_metadata_stage(
                workflow.run_output_dir, "stage1_search", "completed",
                extra_fields={
                    "episodes": int(stage1_completed_episodes),
                    "completed_episodes": int(stage1_completed_episodes),
                    "target_episodes": int(workflow.stage1_rl_episode_limit),
                    "stop_reason": stage1_stop_reason,
                    "best_reward": float(best_reward),
                    "best_cost": float(best_cost),
                },
            )
        stage1_data_writer.write_summary({
            "status": "completed",
            "stop_reason": stage1_stop_reason,
            "completed_episodes": int(stage1_completed_episodes),
            "target_episodes": int(workflow.stage1_rl_episode_limit),
            "ppo_updates": int(gtrxl_ppo_update_count),
            "best_reward": float(best_reward),
            "best_cost": float(best_cost),
            "best_config": best_config,
            "warnings": stage1_warnings,
            "episode_count": len(episode_rewards),
            "entropy_points": len(episode_entropies),
        })
        stage1_data_writer.close()


        try:
            _portable_path = os.path.join(
                os.path.dirname(workflow.stage1_step_info_file),
                "stage1_policy.pt",
            )
            torch.save(
                {
                    "version": 2,
                    "kind": "stage1_gtrxl_policy",
                    "net_state_dict": gtrxl_net.state_dict(),
                    "arch": {
                        "num_layers": int(workflow.total_layers),
                        "num_actions": int(stage1_config.NUM_GELU_ACTIONS),
                        "continuous_dim": int(stage1_config.POLICY_CONTINUOUS_DIM),
                        "d_model": int(stage1_config.GTRXL_D_MODEL),
                        "n_heads": int(stage1_config.GTRXL_N_HEADS),
                        "n_gtrxl_layers": int(stage1_config.GTRXL_N_LAYERS),
                        "d_ff": int(stage1_config.GTRXL_D_FF),
                        "dropout": float(stage1_config.GTRXL_DROPOUT),
                        "enable_cost_critic": bool(is_safe_lagrangian),
                    },
                    "metadata": {
                        "trained_episodes": int(stage1_completed_episodes),
                        "best_reward": float(best_reward),
                        "best_cost": float(best_cost),
                        "error_threshold": float(workflow.error_threshold),
                        "correlation_drop_ratio": float(workflow.correlation_drop_ratio),
                    },
                },
                _portable_path,
            )
            workflow.log(f"  Stage-1 policy saved to {_portable_path}")
        except Exception as _e:
            workflow.log(f"  [迁移][警告] portable policy 保存失败：{_e}")


        best_config, used_baseline = workflow._select_stage1_reward_best_config(
            best_config,
            best_reward,
            cost_ref_gelu,
            cost_ref_softmax,
            base_tot_c,
        )

        if used_baseline:
            workflow.log("\n未找到可行解，使用基线配置。")
        else:
            workflow.log(
                "\n[Stage-1] 最终配置使用原始 PPO reward-best；"
                "GELU/Softmax 为确定性替换，不再按 window 二次评估重排。"
            )

        workflow.log(f"\n--- PPO训练完成（PPO Training Completed） ---")
        workflow.log(f"已找到最优配置（通过RL）（Best Configuration Found by RL）：")
        workflow.log(f"  GELU配置: {best_config['gelu'].tolist()}")
        workflow.log(f"  Softmax配置: {best_config['softmax'].tolist()}")
        workflow.log(f"  成本（Cost）: {best_config['cost']:.2f}, 奖励（Reward）: {best_config['reward']:.4f}")


    if len(episode_rewards) > 0:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            episodes = np.arange(1, len(episode_rewards) + 1)
            rewards = np.array(episode_rewards, dtype=np.float32)
            losses = np.array(episode_losses, dtype=np.float32)
            metric1s = np.array(episode_metric1s, dtype=np.float32)
            metric2s = np.array(episode_metric2s, dtype=np.float32)


            metric_names_tuple = workflow.get_metric_names()
            _num_m = workflow.get_num_metrics()
            _m1_name = metric_names_tuple[0]
            _m2_name = metric_names_tuple[1] if _num_m > 1 else None


            window = min(max(5, stage1_config.PPO_UPDATE_INTERVAL // 5), 50)

            def compute_ma(data):
                if len(data) >= window:
                    kernel = np.ones(window, dtype=np.float32) / window
                    return np.convolve(data, kernel, mode="valid")
                return data

            rewards_ma = compute_ma(rewards)
            losses_ma = compute_ma(losses)
            metric1s_ma = compute_ma(metric1s)
            metric2s_ma = compute_ma(metric2s) if _num_m > 1 else None

            if len(rewards) >= window:
                episodes_ma = episodes[window - 1:]
            else:
                episodes_ma = episodes

            dataset_info = f" ({workflow.data_path})"
            val_guided_info = " [Stage-1 Calib KL]"

            if _num_m == 1:
                fig, axes = plt.subplots(1, 3, figsize=(18, 5))
                fig.suptitle(f"PPO Training Curves{dataset_info}{val_guided_info}", fontsize=14, fontweight='bold')

                ax1 = axes[0]
                ax1.plot(episodes, rewards, label="Episode Reward", alpha=0.6, color='blue')
                ax1.plot(episodes_ma, rewards_ma, label=f"Moving Avg ({window})", linewidth=2, color='darkblue')
                ax1.set_xlabel("Episode"); ax1.set_ylabel("Reward")
                ax1.set_title("Episode Reward"); ax1.grid(True, alpha=0.3); ax1.legend()

                ax2 = axes[1]
                ax2.plot(episodes, losses, label="Loss", alpha=0.6, color='red')
                ax2.plot(episodes_ma, losses_ma, label=f"Moving Avg ({window})", linewidth=2, color='darkred')
                ax2.set_xlabel("Episode"); ax2.set_ylabel("Loss")
                ax2.set_title("Loss (lower is better)"); ax2.grid(True, alpha=0.3)
                ax2.axhline(y=base_loss, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='Baseline')
                ax2.legend()

                ax3 = axes[2]
                ax3.plot(episodes, metric1s, label=_m1_name, alpha=0.6, color='green')
                ax3.plot(episodes_ma, metric1s_ma, label=f"Moving Avg ({window})", linewidth=2, color='darkgreen')
                ax3.set_xlabel("Episode"); ax3.set_ylabel(_m1_name)
                ax3.set_title(f"{_m1_name} (higher is better)"); ax3.grid(True, alpha=0.3)
                ax3.axhline(y=base_p, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='Baseline')
                ax3.legend()
            else:
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                fig.suptitle(f"PPO Training Curves{dataset_info}{val_guided_info}", fontsize=14, fontweight='bold')

                ax1 = axes[0, 0]
                ax1.plot(episodes, rewards, label="Episode Reward", alpha=0.6, color='blue')
                ax1.plot(episodes_ma, rewards_ma, label=f"Moving Avg ({window})", linewidth=2, color='darkblue')
                ax1.set_xlabel("Episode"); ax1.set_ylabel("Reward")
                ax1.set_title("Episode Reward"); ax1.grid(True, alpha=0.3); ax1.legend()

                ax2 = axes[0, 1]
                ax2.plot(episodes, losses, label="Loss", alpha=0.6, color='red')
                ax2.plot(episodes_ma, losses_ma, label=f"Moving Avg ({window})", linewidth=2, color='darkred')
                ax2.set_xlabel("Episode"); ax2.set_ylabel("Loss")
                ax2.set_title("Loss (lower is better)"); ax2.grid(True, alpha=0.3)
                ax2.axhline(y=base_loss, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='Baseline')
                ax2.legend()

                ax3 = axes[1, 0]
                ax3.plot(episodes, metric1s, label=_m1_name, alpha=0.6, color='green')
                ax3.plot(episodes_ma, metric1s_ma, label=f"Moving Avg ({window})", linewidth=2, color='darkgreen')
                ax3.set_xlabel("Episode"); ax3.set_ylabel(_m1_name)
                ax3.set_title(f"{_m1_name} (higher is better)"); ax3.grid(True, alpha=0.3)
                ax3.axhline(y=base_p, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='Baseline')
                ax3.legend()

                ax4 = axes[1, 1]
                ax4.plot(episodes, metric2s, label=_m2_name, alpha=0.6, color='purple')
                ax4.plot(episodes_ma, metric2s_ma, label=f"Moving Avg ({window})", linewidth=2, color='darkviolet')
                ax4.set_xlabel("Episode"); ax4.set_ylabel(_m2_name)
                ax4.set_title(f"{_m2_name} (higher is better)"); ax4.grid(True, alpha=0.3)
                ax4.axhline(y=base_s, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='Baseline')
                ax4.legend()

            plot_path = workflow.stage1_training_curve_path
            plt.tight_layout()
            plt.savefig(plot_path, dpi=150)
            plt.close()
            workflow.log(f"PPO训练曲线已保存至（PPO training curves saved to）: {plot_path}")

            if episode_entropies:
                update_episodes = np.arange(stage1_config.PPO_UPDATE_INTERVAL, len(episode_rewards) + 1, stage1_config.PPO_UPDATE_INTERVAL)
                entropies = np.array(episode_entropies, dtype=np.float32)
                if len(update_episodes) == len(entropies):
                    fig_ent, ax_ent = plt.subplots(1, 1, figsize=(10, 5))
                    ax_ent.plot(update_episodes, entropies, label="Policy Entropy", alpha=0.8, color='teal', marker='o', markersize=3)
                    window_ent = min(5, max(1, len(entropies) // 5))
                    if len(entropies) >= window_ent:
                        kernel_ent = np.ones(window_ent, dtype=np.float32) / window_ent
                        ent_ma = np.convolve(entropies, kernel_ent, mode="valid")
                        ax_ent.plot(update_episodes[window_ent - 1:], ent_ma, label=f"Moving Avg ({window_ent})", linewidth=2, color='darkgreen')
                    ax_ent.set_xlabel("Episode (at PPO update)")
                    ax_ent.set_ylabel("Entropy")
                    ax_ent.set_title("PPO Training: Policy Entropy over Episodes")
                    ax_ent.grid(True, alpha=0.3)
                    ax_ent.legend()
                    plt.tight_layout()
                    entropy_plot_path = workflow.stage1_entropy_curve_path
                    plt.savefig(entropy_plot_path, dpi=150)
                    plt.close()
                    workflow.log(f"PPO熵曲线已保存至（PPO entropy curve saved to）: {entropy_plot_path}")
                else:
                    workflow.log(f"[警告] 熵曲线未绘制（Entropy curve not plotted）: update_episodes长度={len(update_episodes)}, entropies长度={len(entropies)}")
        except Exception as e:
            workflow.log(f"[警告] PPO训练曲线绘制失败（Failed to plot PPO training curves）: {e}")


    if best_config is not None and not workflow.skip_stage1_rl:
        workflow._write_stage1_best_config_file(
            best_config=best_config,
            completed_episodes=stage1_completed_episodes,
        )

    workflow.log("\n" + "="*60)
    workflow.log("最终评估报告（FINAL EVALUATION REPORT）（验证集）")
    workflow.log("="*60)



    return best_config, base_gelu, base_softmax
