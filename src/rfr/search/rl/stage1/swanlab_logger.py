"""Optional lightweight SwanLab logger for Stage-1 RL (local dashboard & cloud)."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from typing import Any, Mapping, Optional


def _has_swanlab_credentials() -> bool:
    if str(os.environ.get("SWANLAB_API_KEY", "")).strip():
        return True
    netrc_path = os.path.expanduser("~/.swanlab/.netrc")
    return os.path.isfile(netrc_path)


def _normalize_swanlab_mode(raw_mode: str) -> str:
    mode = str(raw_mode or "").strip().lower()
    if mode == "cloud":
        return "online"
    if mode in ("online", "local", "offline", "disabled"):
        return mode
    if not mode:
        return "online" if _has_swanlab_credentials() else "local"
    return mode


class Stage1SwanLabLogger:
    """Zero-overhead SwanLab logger that stays disabled unless explicitly configured."""

    def __init__(
        self,
        *,
        project: str = "",
        run_name: str = "",
        mode: str = "",
        run_dir: Optional[str] = None,
        config: Optional[Mapping[str, Any]] = None,
        log_fn=None,
    ) -> None:
        self._log = log_fn or (lambda _msg: None)
        self._run = None
        self.enabled = False
        self.mode: str = "disabled"
        self.log_dir: Optional[str] = None
        self._temp_log_dir: Optional[str] = None

        resolved_project = str(
            project or os.environ.get("SWANLAB_PROJECT", "")
        ).strip()
        resolved_mode_raw = str(
            mode or os.environ.get("SWANLAB_MODE", "")
        ).strip().lower()
        resolved_name = str(
            run_name
            or os.environ.get("SWANLAB_EXP_NAME", "")
            or os.environ.get("SWANLAB_NAME", "")
        ).strip()

        if resolved_mode_raw == "disabled" or not resolved_project:
            return

        resolved_mode = _normalize_swanlab_mode(resolved_mode_raw)
        if resolved_mode == "disabled":
            return

        try:
            import swanlab
        except ImportError:
            self._log(
                "[SwanLab][警告] 已配置 swanlab_project 但当前环境未安装 swanlab，"
                "自动降级为仅本地日志记录。"
            )
            return

        init_kwargs: dict[str, Any] = {
            "project": resolved_project,
            "config": dict(config or {}),
            "mode": resolved_mode,
        }
        if resolved_name:
            init_kwargs["name"] = resolved_name
        if resolved_mode == "online":
            init_kwargs["on_online_error"] = "offline"
            # In cloud mode, buffer in a temporary directory and remove it on finish()
            # so cloud runs do not leave local swanlog files accumulating on disk.
            temp_dir = tempfile.mkdtemp(prefix="rfr_swanlab_cloud_")
            init_kwargs["log_dir"] = temp_dir
            self._temp_log_dir = temp_dir
            self.log_dir = temp_dir
        elif run_dir:
            swanlog_dir = os.path.join(str(run_dir), "swanlog")
            os.makedirs(swanlog_dir, exist_ok=True)
            init_kwargs["log_dir"] = swanlog_dir
            self.log_dir = swanlog_dir

        try:
            self._run = swanlab.init(**init_kwargs)
            self.enabled = self._run is not None
            self.mode = resolved_mode if self.enabled else "disabled"
            if self.enabled:
                self._log(
                    f"  [SwanLab] 已启用日志上报: project={resolved_project}"
                    + (f", name={resolved_name}" if resolved_name else "")
                    + f", mode={resolved_mode}"
                    + (
                        " (云端同步，结束后自动清理临时缓存)"
                        if self._temp_log_dir is not None
                        else (f", log_dir={self.log_dir}" if self.log_dir else "")
                    )
                )
        except Exception as exc:
            self._run = None
            self.enabled = False
            if self._temp_log_dir is not None:
                shutil.rmtree(self._temp_log_dir, ignore_errors=True)
                self._temp_log_dir = None
                self.log_dir = None
            self._log(
                f"[SwanLab][警告] swanlab.init 失败 ({type(exc).__name__}: {exc})，"
                "自动降级为仅本地日志记录。"
            )

    def log(self, metrics: Mapping[str, Any], *, step: Optional[int] = None) -> None:
        if not self.enabled or self._run is None:
            return
        payload: dict[str, Any] = {}
        for k, v in metrics.items():
            if v is None:
                continue
            if isinstance(v, bool):
                payload[str(k)] = int(v)
            elif isinstance(v, (int, float)):
                if isinstance(v, float) and not math.isfinite(v):
                    continue
                payload[str(k)] = v
        if not payload:
            return
        try:
            if step is not None:
                self._run.log(payload, step=int(step))
            else:
                self._run.log(payload)
        except Exception as exc:
            self._log(f"[SwanLab][警告] 指标上报失败: {exc}")

    def finish(self, summary: Optional[Mapping[str, Any]] = None) -> None:
        if not self.enabled or self._run is None:
            return
        finish_ok = False
        try:
            _ = summary
            self._run.finish()
            finish_ok = True
        except Exception as exc:
            self._log(f"[SwanLab][警告] swanlab.finish 异常: {exc}")
        finally:
            self._run = None
            self.enabled = False
            if finish_ok and self._temp_log_dir is not None:
                shutil.rmtree(self._temp_log_dir, ignore_errors=True)
                self._temp_log_dir = None
                self.log_dir = None
