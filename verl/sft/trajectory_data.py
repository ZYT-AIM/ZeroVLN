"""Shared SAGE trajectory rendering and action-expert targets."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.request
import numpy as np

# Match the trajectory convention used by the action expert.
_BASE_CONV = os.environ.get("TRAJECTORY_BASE_CONVENTION", "1") == "1"


def _flip_to_base(arr, has_yaw: bool):
    """Y左 delta → Y右 delta（dy→-dy, has_yaw 时 dyaw→-dyaw + wrap[-π,π]）。
    对齐 raw_waypoints._flip_y_dy。arr: (N,2|3) ndarray，返回同形 float32。"""
    out = np.array(arr, dtype=np.float32).copy()
    out[:, 1] = -out[:, 1]
    if has_yaw and out.shape[1] >= 3:
        out[:, 2] = -out[:, 2]
        out[:, 2] = (out[:, 2] + np.pi) % (2 * np.pi) - np.pi  # wrap [-π,π)
    return out

# 部署同款 token（fm_policy:53-58），prompt 串逐字对齐 _build_prompt_ids。
IMAGE_TOKEN = "<image>"
WP_TOKEN = "<input_waypoint>"

_PROMPT_VARIANT = os.environ.get("PROMPT_VARIANT", "legacy").lower()
_PROMPT_ENDINGS = {
    "legacy": "\nPredict the goal point and trajectory.",    # 变体 A 结尾（历史混合体，非 0729 原样）
    "base_c": "\nPredict the goal point and keep moving.",   # 变体 C 结尾（0729 walk_around 原样）
}

# ---- _WAYPOINT_WP_STATS（= _CE_WP_STATS，和 RL 部署 fm_policy._WAYPOINT 同一套）----
WAYPOINT_STATS = {
    "dx": {"q01": -0.10273411870002747, "q99": 0.1031249612569809},
    "dy": {"q01": -0.10309220850467682, "q99": 0.10309189558029175},
    "dyaw": {"q01": -0.5668500065803528, "q99": 0.5747644901275635},
}

W, H, HFOV_DEG = 640, 480, 120.0
FX = W / (2.0 * math.tan(math.radians(HFOV_DEG) / 2.0))
CAM_INTRINSICS = f"1 PINHOLE {W} {H} {FX:.4f} {FX:.4f} {W/2:.1f} {H/2:.1f}"


def normalize_waypoints(wp: np.ndarray) -> np.ndarray:
    """data.py _normalize_waypoints 同公式：quantile→[-1,1] clip[-2,2]，每 dim 独立。"""
    q01 = np.array([WAYPOINT_STATS["dx"]["q01"], WAYPOINT_STATS["dy"]["q01"], WAYPOINT_STATS["dyaw"]["q01"]], np.float32)
    q99 = np.array([WAYPOINT_STATS["dx"]["q99"], WAYPOINT_STATS["dy"]["q99"], WAYPOINT_STATS["dyaw"]["q99"]], np.float32)
    norm = (wp - q01) / (q99 - q01 + 1e-8) * 2.0 - 1.0
    return np.clip(norm, -2.0, 2.0)


def render_frame(render_url: str, scene_id: str, x: float, y: float, z: float, yaw: float,
                 preloaded: set, cam_intrinsics: str = None) -> bytes:
    """POST /render_gs_xyz_euler → JPEG bytes。首次用 scene 先 /preload。

    ``cam_intrinsics`` 默认 None → 用本模块的 CAM_INTRINSICS（120° HFOV）。
    其他后端（sage 105.3°）传自己的内参串复用同一路径，。"""
    if cam_intrinsics is None:
        cam_intrinsics = CAM_INTRINSICS
    if scene_id not in preloaded:
        try:
            req = urllib.request.Request(render_url + "/preload",
                                         data=json.dumps({"scene_id": scene_id}).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=60).read()
        except Exception:
            pass  # render server 可能已 load，忽略
        preloaded.add(scene_id)
    payload = json.dumps({"scene_id": scene_id, "x": x, "y": y, "z": z,
                          "roll": 0.0, "pitch": 0.0, "yaw": yaw,
                          "degree_flag": False, "cam_intrinsics": cam_intrinsics}).encode()
    req = urllib.request.Request(render_url + "/render_gs_xyz_euler", data=payload,
                                 headers={"Content-Type": "application/json"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            last = e
            time.sleep(1)
    raise RuntimeError(f"render {scene_id} ({x:.2f},{y:.2f},{yaw:.2f}) failed: {last}")


def arc_resample_future(xs, ys, yaws, i: int, step_m=0.1, horizon_m=3.2, n=32):
    """从 path 第 i 点起，按弧长取未来 horizon_m 内 n 步的 (x,y,yaw)。
    path 点间距 ~0.15m，每步 0.1m → 插值。yaw unwrap 后线性插值。"""
    x0, y0 = xs[i], ys[i]
    # 累积弧长（从 i 起）
    seg = np.array([math.hypot(xs[j+1]-xs[j], ys[j+1]-ys[j]) for j in range(i, len(xs)-1)])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < horizon_m * 0.5:  # 剩余路径太短（不到 1.6m），跳过
        return None
    # 目标弧长点（step, 2*step, ..., n*step）——**不含 arc=0 起点**，对齐 base
    # _interpolate_and_resample_trajectory 的"origin + N 个未来点"结构：filtered 用
    # start_point(0,0) + traj[1:]（排除当前 pose），resample 到 N+1 含 origin，再
    # _xy_to_delta_xyt diff 出 N 个真实 delta（poses[0] 是真实首步，无前导零）。
    # 若含 arc=0，cum[0]=origin，relative_future 的 prepend+diff 后 delta[0]=0
    # （前导零 no-op），与 base 结构错配。故 targets 从 step 起，clip 到 cum[-1]。
    targets = np.minimum(np.arange(1, n + 1) * step_m, cum[-1])
    xs_i, ys_i = np.array(xs[i:]), np.array(ys[i:])
    yaws_i = np.array(yaws[i:])
    # unwrap yaw
    yaws_unwrapped = np.unwrap(yaws_i)
    fx = np.interp(targets, cum, xs_i)
    fy = np.interp(targets, cum, ys_i)
    fyaw = np.interp(targets, cum, yaws_unwrapped)
    return fx, fy, fyaw


def relative_future(fx, fy, fyaw, x0, y0, yaw0):
    """future 点的**单步 ego delta** (dx,dy,dyaw)，对齐 base/canon 的"单步增量"GT。

    先算未来点相对 current 的**累积** ego 轨迹（2D 旋转到 robot 系，x 前/y 左；
    yaw from +x→+y，R(-yaw0)=[[cos,sin],[-sin,cos]]），再 prepend 原点
    (0,0,0) 后 np.diff 成**单步增量**（相邻点之差，每步 ~0.1m 落进 _WAYPOINT q99≈0.103
    量程不饱和）。

    对齐 训练数据集._xy_to_delta_xyt（resample 到 N+1 含 origin →
    diff → N 个单步 delta）+ convert_deploy_to_jsonl._normalize_gt_wp_from_dump
    （output_waypoints 累计绝对轨迹 → prepend origin → np.diff → 单步增量 →
    归一化）。执行侧 fm_action.execute_waypoint 把每个 waypoint 当"从当前 pose
    出发的独立 ego 增量"逐点执行（turn→fwd→turn ×32），故 GT 必须是单步 delta，
    不能是累积位置（旧版累积→40.7% 撞 clip 饱和→闭环原地蹭/撞墙 success=0）。

    dyaw 同理取相邻差：diff 后 = fyaw[k]-fyaw[k-1] = 单步 heading 变化（fyaw 已
    unwrap，无 wrap 问题）。
    """
    c, s = math.cos(yaw0), math.sin(yaw0)
    dx = c * (fx - x0) + s * (fy - y0)
    dy = -s * (fx - x0) + c * (fy - y0)
    dyaw = fyaw - yaw0  # 累积 heading 变化（已 unwrap）
    cum = np.stack([dx, dy, dyaw], axis=1).astype(np.float32)  # (n,3) 累积 ego 轨迹
    # prepend 原点 (0,0,0) → np.diff → 单步 delta (n,3)，与执行侧"逐点独立增量"自洽
    pts = np.vstack([np.zeros((1, 3), dtype=np.float32), cum])  # (n+1,3)
    return np.diff(pts, axis=0).astype(np.float32)             # (n,3) 单步 delta


def build_prompt(instruction: str, n: int) -> str:
    """部署同款 prompt（fm_policy._build_prompt_ids 的 content 段，pre-replace）。
    含 `<image>` → data.py auto-fill 跳过 → replace_image_tokens 转 vision token（同部署）。
    结尾随 PROMPT_VARIANT 切换（legacy/base_c），见模块 _PROMPT_ENDINGS 注释。"""
    ending = _PROMPT_ENDINGS.get(_PROMPT_VARIANT, _PROMPT_ENDINGS["legacy"])
    return (IMAGE_TOKEN * n + " " + WP_TOKEN * n +
            f" anonymous Instruction: {instruction}{ending}")
