> 开源版本运行入口见根 README；使用 `scripts/env/environment.example.sh` 配置自己的环境。

# 独立安装环境：PPU、NVIDIA 与 VLN Demo

本文从 **Ubuntu 基础系统 + 独立安装包/源码** 描述环境，不以已有业务镜像、其他人的 venv 或复制 site-packages 为安装前提。流程入口见 [README](README.md)，页面怎么玩见 [README 中的浏览器部署说明](README.md#browser-console)。

## 1. 两类硬件、两种用途

| 硬件 | 训练/模型环境 | Demo/仿真环境 |
|---|---|---|
| PPU | `train-ppu`：厂商 PyTorch/vLLM/Triton/算子 + 本项目 | `demo-ppu`：厂商 PyTorch + Habitat/Mesa + PPU 3DGS 扩展 |
| NVIDIA | `train-cuda`：官方 CUDA PyTorch + 本项目；官方 vLLM 独立 `serve-cuda` | `demo-cuda`：CUDA PyTorch + Habitat/Mesa + 重新编译的 CUDA 3DGS 扩展 |

**模型服务与仿真环境分开。** Habitat 使用 NumPy 1.x；模型服务的依赖可能要求 NumPy 2.x。v8 统一页面让模型服务和 Gym/renderer 各用自己的环境，网页不需要把所有包装进同一个 Python。

本次材料分为：

- [common.txt](requirements/common.txt)：公共 Python 依赖。
- [train.txt](requirements/train.txt)：SFT/FM/RL 上层依赖；不含硬件 wheel。
- [demo.txt](requirements/demo.txt)：网页、导航仿真和 3DGS Python 依赖；原生扩展另编译。
- [ppu-wheels.txt](requirements/ppu-wheels.txt)：**仅从厂商 wheelhouse 安装**的 PPU 组件版本。
- [ppu-serving.txt](requirements/ppu-serving.txt)：PPU vLLM声明的公共服务依赖，单独说明transformers冲突。
- [nvidia-serving.txt](requirements/nvidia-serving.txt)：官方 NVIDIA vLLM 独立服务环境。

安装清单按系统依赖、硬件组件、Python 包和源码扩展组织，分别给出 PPU 与 NVIDIA 的安装步骤。

## 2. 基础系统与公共工具

参考系统为 Ubuntu 24.04 x86_64、Python 3.12。以下命令只用于**新目标机器/新构建环境**，不修改正在运行的共享环境：

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  python3.12 python3.12-dev python3.12-venv \
  git git-lfs ca-certificates curl pkg-config build-essential ninja-build cmake \
  libgomp1 libopenblas-dev libjpeg-dev libpng-dev zlib1g-dev libglm-dev \
  libegl1 libegl-mesa0 libgl1 libglx-mesa0 libgl1-mesa-dri libgbm1 \
  libopengl0 libegl1-mesa-dev libglvnd-dev xorg-dev freeglut3-dev \
  ffmpeg libglib2.0-0t64 libsm6 libxext6 libxrender1
```

Mesa/EGL/GBM/DRI 组件使用同一仓库发行版的一组兼容包，不手工混装不同构建后缀。CPU renderer 还需要 `g++`、OpenMP，首次使用在本地缓存编译 C++ 合成器。

创建环境时不用 `--system-site-packages`，避免暗中依赖旧镜像：

```bash
ENV_ROOT="${ENV_ROOT:-$HOME/.venvs/zerovln}"
mkdir -p "$ENV_ROOT"
python3.12 -m venv "$ENV_ROOT/train-ppu"
python3.12 -m venv "$ENV_ROOT/demo-ppu"
# NVIDIA机器使用同样方式创建train-cuda、demo-cuda，必要时另建serve-cuda。
```

设置 `REPO` 为包含本次文档的 Git checkout 绝对路径。每套环境先安装构建工具：

```bash
: "${ENV_ROOT:?环境根}" "${REPO:?项目checkout绝对路径}"
"$ENV_ROOT/train-ppu/bin/python" -m pip install 'setuptools>=77,<81' wheel 'cmake<4' ninja packaging
"$ENV_ROOT/demo-ppu/bin/python" -m pip install 'setuptools>=77,<81' wheel 'cmake<4' ninja packaging
```

编译缓存、pip 临时目录放本机本地目录；需要保存的 wheel、构建日志和环境回执写 `/data/zerovln/artifacts/<EXPR_NAME>/`。以下各节安装时都使用目标环境的 `python -m pip`。

## 3. PPU 环境：从 SDK 和 wheel 重建

### 3.1 系统侧材料

宿主机安装与目标 PPU 匹配的驱动；容器/用户态安装厂商 SDK、编译器、数学库及通信库。它们是独立安装输入，不由 pip 提供，也不是从已有业务镜像复制出来。

安装与设备配套的 SDK、驱动与通信库（PCCL），以及与 SDK 兼容的 PyTorch、vLLM 和原生算子。Python 依赖见 [ppu-wheels.txt](requirements/ppu-wheels.txt)。

拿到 SDK 后按该发行包的安装说明安装，再初始化：

```bash
source "${PPU_SDK:?设置厂商 SDK 安装目录}/envsetup.sh" cuda
```

当前开源入口继承已激活的 SDK/CUDA 环境。PPU 按实际安装位置 source SDK；启动器自动选择安装步骤中的训练和模拟环境。采用其他安装位置时可覆盖 PYTHON 和 RYNNBRAIN_VENV。

### 3.2 Python 安装次序

准备 `PPU_WHEELHOUSE`：包含上述厂商 wheel 及厂商发布的传递依赖。torch/torchvision 的名称和普通 CUDA 包相同，**不能省略 `--no-index` 后让 pip 从公共源回退下载**。

```bash
: "${PPU_WHEELHOUSE:?独立厂商wheel目录}" "${ENV_ROOT:?}" "${REPO:?}"
# 完整模型环境：只从厂商材料安装硬件组件，避免自动替换成NVIDIA包。
"$ENV_ROOT/train-ppu/bin/python" -m pip install \
  --no-index --find-links "$PPU_WHEELHOUSE" --no-deps -r "$REPO/requirements/ppu-wheels.txt"
"$ENV_ROOT/train-ppu/bin/python" -m pip install -r "$REPO/requirements/train.txt"
"$ENV_ROOT/train-ppu/bin/python" -m pip install -r "$REPO/requirements/ppu-serving.txt"

# 仿真环境仅需PPU torch/vision，不安装整套vLLM。
"$ENV_ROOT/demo-ppu/bin/python" -m pip install \
  --no-index --find-links "$PPU_WHEELHOUSE" --no-deps torch==2.9.0 torchvision==0.24.0
"$ENV_ROOT/demo-ppu/bin/python" -m pip install -r "$REPO/requirements/demo.txt"
```

`--no-deps` 用于避免硬件 wheel 的解析器更换平台；传递依赖由公共 profile 与厂商配套清单安装。torch 的 filelock、typing-extensions、sympy、networkx、Jinja2、fsspec，以及 vLLM 的 FastAPI、tokenizers、protobuf、openai、llguidance、xgrammar、compressed-tensors、FlashInfer/DeepGEMM 等，公共依赖已经按该wheel元数据列入 `ppu-serving.txt`；专用算子仍须按厂商该构建的完整依赖清单安装。`train.txt` 并不是 vLLM 全套传递依赖锁；独立 wheelhouse 应包含厂商配套清单，不能用盲目升级所有包替代。

Qwen 模型类要求 Transformers 5.x。选择兼容该版本的厂商 vLLM 构建，并检查项目的 bootstrap 补丁和算子依赖。

如需单独安装 causal-conv1d，将 launch plan 的 `fast_kernel_overlay` 指向与目标 PyTorch ABI 匹配的安装目录。

## 4. NVIDIA 环境：官方 CUDA 栈与独立模型服务

### 4.1 训练 / FM / 3DGS

宿主安装支持所选 CUDA 版本的 NVIDIA 驱动；容器运行另需 NVIDIA Container Toolkit。编译 rasterizer/FlashAttention/causal-conv1d 需要完整 CUDA Toolkit（含 nvcc），仅安装 PyTorch wheel 不提供整套编译工具链。

本项目对应 PyTorch 2.9.0，可选官方 CUDA 12.8 构建作为 NVIDIA 迁移基线：

```bash
: "${ENV_ROOT:?}" "${REPO:?}"
python3.12 -m venv "$ENV_ROOT/train-cuda"
python3.12 -m venv "$ENV_ROOT/demo-cuda"
for env_name in train-cuda demo-cuda; do
  "$ENV_ROOT/$env_name/bin/python" -m pip install 'setuptools>=77,<81' wheel 'cmake<4' ninja packaging
  "$ENV_ROOT/$env_name/bin/python" -m pip install \
    torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
done
"$ENV_ROOT/train-cuda/bin/python" -m pip install -r "$REPO/requirements/train.txt"
"$ENV_ROOT/demo-cuda/bin/python" -m pip install -r "$REPO/requirements/demo.txt"
# CUDA Toolkit 12.8已独立安装到该位置：
export CUDA_HOME=/usr/local/cuda-12.8
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
```

该 torch/vision/cu128 组合来自 [PyTorch 官方版本安装表](https://pytorch.org/get-started/previous-versions/)。不要加载 PPU SDK、PCCL 或 PPU Triton；Triton/NCCL 使用 NVIDIA PyTorch 的匹配依赖。FM 的 FLA、causal-conv1d、FlashAttention 按目标 torch/CUDA 版本安装/重编译；不能将 PPU 的同名 wheel 或 overlay 移来复用。下面按目标 torch/CUDA 环境从源码安装算子：

```bash
"$ENV_ROOT/train-cuda/bin/python" -m pip install flash-linear-attention==0.5.0
MAX_JOBS=4 "$ENV_ROOT/train-cuda/bin/python" -m pip install --no-build-isolation \
  causal-conv1d==1.7.0 flash-attn==2.7.4.post1
```

### 4.2 NVIDIA vLLM 与联合 RL 的配置

官方 vLLM 0.18.0 绑定 **torch 2.10.0、torchvision 0.25.0**，并声明 **transformers<5**。来源：[官方 CUDA requirements](https://raw.githubusercontent.com/vllm-project/vllm/v0.18.0/requirements/cuda.txt)、[公共 requirements](https://raw.githubusercontent.com/vllm-project/vllm/v0.18.0/requirements/common.txt)。

普通 Demo 的模型服务可独立建环境，再通过 HTTP 连接：

```bash
python3.12 -m venv "$ENV_ROOT/serve-cuda"
"$ENV_ROOT/serve-cuda/bin/python" -m pip install -r "$REPO/requirements/nvidia-serving.txt"
```

模型服务同时配置 Qwen 模型、processor 和项目的 query-tail/native-context 扩展。不要将 `nvidia-serving.txt` 和 `train.txt` 合成一个要求集，也不要把两个环境的 site-packages 拼到一起。

**当前 RLOO 同卡共置训练/rollout 不能仅靠独立 HTTP 服务替代。** NVIDIA 全链迁移还需对齐训练器与 vLLM 的 torch/transformers 版本、项目 worker/权重同步接口、PPU专用路径与算子。

## 5. Habitat / Mesa：不用旧共享 venv

两种硬件均在自己的 `demo-*` 环境安装 Habitat。R2R/RxR 默认 CPU 软件 EGL，避免与大脑争用显存：

```bash
export EGL_PLATFORM=surfaceless
export LIBGL_ALWAYS_SOFTWARE=1
export MESA_LOADER_DRIVER_OVERRIDE=llvmpipe
export HABITAT_SIM_GPU_DEVICE_ID=-1
```

安装与 Habitat-Sim 匹配的 Magnum 和 Python 绑定，并初始化相应的 Git 子模块。

独立源码构建模板（在新机器的本地 Git 源码目录，`DEMO_PY` 是刚创建的 `demo-ppu/bin/python` 或 `demo-cuda/bin/python`）：

```bash
: "${DEPS_ROOT:?本地源码依赖根}" "${DEMO_PY:?仿真环境python绝对路径}"
git clone --recursive --branch v0.2.4 https://github.com/facebookresearch/habitat-sim.git "$DEPS_ROOT/habitat-sim"
cd "$DEPS_ROOT/habitat-sim"
git submodule update --init --recursive
HEADLESS=1 WITH_CUDA=0 "$DEMO_PY" -m pip install --no-build-isolation --no-deps .
```

方法来自 [Habitat-Sim 0.2.4 官方源码构建说明](https://raw.githubusercontent.com/facebookresearch/habitat-sim/v0.2.4/BUILD_FROM_SOURCE.md)。`WITH_CUDA=0` 指 Habitat 仿真器，**不关闭单独 3DGS renderer 的 GPU**。Python 3.12 构建使用兼容的 C++/pybind11 子模块，并记录其实际 Git 版本。

Habitat-Lab 使用与 RynnBrain 相容的源码，提供 `habitat` 模块及 Hydra 配置。选择与 Habitat-Sim 兼容的版本后，使用 `"$DEMO_PY" -m pip install --no-build-isolation --no-deps <本地checkout>/habitat-lab`。

## 6. 我们如何适配 PPU 3DGS 渲染

### 6.1 代码与真实适配范围

主仓维护的 renderer 在 `third_party/gaussian_renderer/`，来源记录为 [UPSTREAM.json](third_party/gaussian_renderer/UPSTREAM.json)：Gaussian renderer `2a0aefb56f1e2d315bba924239e9e8ad9dca9d92` 的 `render_server/`。

GPU 路径沿用 PyTorch `cuda:X` + `torch.utils.cpp_extension.CUDAExtension`，两个原生扩展为：

- `submodules/diff-plane-rasterization`：高斯投影、分桶、排序与光栅化，导出 `diff_plane_rasterization._C`。
- `submodules/simple-knn`：高斯几何初始化所用近邻计算，导出 `simple_knn._C`。

PPU 上的扩展需要与厂商 PyTorch 和 SDK 的 ABI 匹配。

本仓新增/维护的是设备选择、HTTP 服务、相机/场景接入、场景生命周期与缓存、H00 静态边界/蓝色伪影处理，以及 CPU 后端。模型与环境仍通过原 `render_gs`/Gym 接口交互，PPU 与 NVIDIA 的业务接口相同。

### 6.2 两个平台各自编译，不共享 `.so`

GPU 扩展可使用与运行环境匹配的现有构建。如需自行编译，将 `ABOT_RENDER_SOURCE` 指向按上节版本完整检出的上游 `render_server`，包括 CUDA 源码、子模块和 GLM 头文件。`DEMO_PY` 指向目标硬件环境。

```bash
: "${ABOT_RENDER_SOURCE:?完整上游 render_server 路径}" "${DEMO_PY:?}" "${WHEEL_DIR:?数据盘环境构建目录}"
# PPU：先执行第3节SDK初始化；NVIDIA：先配置第4节的CUDA Toolkit。
# NVIDIA可按实际GPU设置TORCH_CUDA_ARCH_LIST；不要把sm_80/sm_90当作PPU ISA。
"$DEMO_PY" -m pip wheel --no-build-isolation --no-deps \
  "$ABOT_RENDER_SOURCE/submodules/diff-plane-rasterization" --wheel-dir "$WHEEL_DIR"
"$DEMO_PY" -m pip wheel --no-build-isolation --no-deps \
  "$ABOT_RENDER_SOURCE/submodules/simple-knn" --wheel-dir "$WHEEL_DIR"
"$DEMO_PY" -m pip install --no-index --find-links "$WHEEL_DIR" --no-deps diff-plane-rasterization simple-knn
```

上述命令通过 `CUDAExtension` 重建扩展。PPU 编译器/工具链的额外构建选项以对应 SDK 发行说明为准。历史 CMake 文件中出现的 NVIDIA architecture 列表不应照搬给 PPU。

Python 小版本、torch ABI、SDK/CUDA、设备 ISA 任一变化，都重新编译；`undefined symbol`、`invalid device function` 不能通过重命名文件或复制旧二进制解决。若从源码包目录导入，确认未被残留 `_C.so` 遮蔽新安装 wheel。正常使用以实际模块 `__file__` 记录溯源。

### 6.3 当前统一评测的 CPU 后端

统一主方法已有 CPU renderer，与旧 GPU 3DGS 路径并存：`gaussian_renderer/cpu.py` 负责投影/协方差/SH，`cpu_composite.cpp` 负责按深度合成。启动前 `SAGE_RENDER_DEVICE=cpu`，同时 `--device cpu`；两者必须一致。`SAGE_CPU_RENDER_CACHE` 指向容器本地缓存，首次使用由 g++ 编译，**不需要 PPU/NVIDIA rasterizer `.so`**。

这是推理渲染后端，不是训练用可微替代品。CPU 路径与 PPU 适配要分开理解：统一评测选择 CPU，是资源与并发配方；原 Demo 四路 3DGS 服务仍可走各平台的 GPU renderer。不能因 SAGE 使用 CPU 就删除大脑/FM 的 GPU 依赖。

## 7. 固定源码、模型与路径接线

独立依赖按 Git 检出：

| 依赖 | 当前版本 |
|---|---|
| 本项目 | 当前 ZeroVLN 仓库，用 `git rev-parse HEAD` 记录版本 |
| upstream VERL | 由 `VERL_SOURCE_ROOT` 指定。联合 RL 参考版本 `b213f118f8df230bc97f68cdc56043623c6babdb`，开环 SFT 参考版本 `1633e1f51545b16b4751f86481b9616fcd23cb64` |
| RynnBrain | `https://github.com/alibaba-damo-academy/RynnBrain.git`，`40f19547941454835ff5e63c22994da74605cfea`，使用 `navigation/` |
| GPU renderer | 已维护在本仓 `third_party/gaussian_renderer/`，来源见上一节 |

当前 scripts/ 下的启动器从 `scripts/env/environment.local.sh` 读取本机配置。按[环境配置](README.md#environment-setup)设置训练解释器、仿真环境和外部资源；多节点任务使用相同的绝对路径。

- 可视化与闭环评测使用 `RYNNBRAIN_VENV`、`RYNNBRAIN_NAV_DIR` 和系统 Mesa。自定义 Mesa 安装可设置 `MESA_ROOT`。模型、训练配置和评测资产通过 `configs/gpu/evaluation.json` 绑定。
- 开环训练使用 `configs/gpu/openloop.json` 中的初始化权重、三源数据与索引。联合 RL 的 `configs/gpu/rloo.yaml` 使用单独的训练清单、Megatron 源码、Ray 地址和 Gym 服务地址。
- 采集使用外部准备的 supervisor plan，其服务命令、运行环境和输入文件需要和目标机器一致。各入口的启动顺序、输出和检查方式见[分链路部署说明](README.md#workflow-deployment)。
