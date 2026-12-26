"""Optional lightweight Weights & Biases (W&B) logger for Stage-1 RL."""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional


class Stage1WandbLogger:
    """Zero-overhead W&B logger that stays disabled unless explicitly configured."""

    def __init__(
        self,
        *,
        project: str = "",
        run_name: str = "",
        mode: str = "",
        run_id: Optional[str] = None,
        run_dir: Optional[str] = None,
        config: Optional[Mapping[str, Any]] = None,
        log_fn=None,
    ) -> None:
        self._log = log_fn or (lambda _msg: None)
        self._run = None
        self.enabled = False

        resolved_project = str(project or os.environ.get("WANDB_PROJECT", "")).strip()
        resolved_mode = str(mode or os.environ.get("WANDB_MODE", "")).strip().lower()
        resolved_name = str(run_name or os.environ.get("WANDB_NAME", "")).strip()

        if resolved_mode == "disabled" or not resolved_project:
            return

        try:
            import wandb
        except ImportError:
            self._log(
                "[W&B][警告] 已配置 wandb_project 但当前环境未安装 wandb，"
                "自动降级为仅本地日志记录。"
            )
            return

        init_kwargs: dict[str, Any] = {
            "project": resolved_project,
            "config": dict(config or {}),
            "resume": "allow",
        }
        if resolved_name:
            init_kwargs["name"] = resolved_name
        if resolved_mode:
            init_kwargs["mode"] = resolved_mode
        if run_id:
            init_kwargs["id"] = str(run_id)[:128]
        if run_dir:
            os.makedirs(run_dir, exist_ok=True)
            init_kwargs["dir"] = str(run_dir)

        try:
            self._run = wandb.init(**init_kwargs)
            self.enabled = self._run is not None
            if self.enabled:
                self._log(
                    f"  [W&B] 已启用日志上报: project={resolved_project}"
                    + (f", name={resolved_name}" if resolved_name else "")
                    + (f", mode={resolved_mode}" if resolved_mode else "")
                )
        except Exception as exc:
            self._run = None
            self.enabled = False
            self._log(
                f"[W&B][警告] wandb.init 失败 ({type(exc).__name__}: {exc})，"
                "自动降级为仅本地日志记录。"
            )

    def log(self, metrics: Mapping[str, Any], *, step: Optional[int] = None) -> None:
        if not self.enabled or self._run is None:
            return
        payload = {
            str(k): v
            for k, v in metrics.items()
            if v is not None
        }
        if not payload:
            return
        try:
            if step is not None:
                self._run.log(payload, step=int(step))
            else:
                self._run.log(payload)
        except Exception as exc:
            self._log(f"[W&B][警告] 指标上报失败: {exc}")

    def finish(self, summary: Optional[Mapping[str, Any]] = None) -> None:
        if not self.enabled or self._run is None:
            return
        try:
            if summary:
                for key, value in summary.items():
                    if value is not None:
                        self._run.summary[str(key)] = value
            self._run.finish()
        except Exception as exc:
            self._log(f"[W&B][警告] wandb.finish 异常: {exc}")
        finally:
            self._run = None
            self.enabled = False
