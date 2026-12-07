<div align="center">

<img src="https://capsule-render.vercel.app/api?type=soft&color=0:1e3a8a,50:0e7490,100:0891b2&height=190&section=header&text=loralake&fontSize=76&fontColor=ffffff&fontAlignY=42&desc=From%20Danbooru%20tags%20to%20an%20Anima%20LoRA&descSize=20&descAlignY=70" width="100%" alt="loralake" />

<p><b>简体中文</b> · <a href="README.en.md">English</a></p>

<p>
<a href="#安装"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" /></a>
<a href="#安装"><img src="https://img.shields.io/badge/PyTorch-2.14.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.14.0" /></a>
<a href="#安装"><img src="https://img.shields.io/badge/CUDA-13.0-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA 13.0" /></a>
<a href="#安装"><img src="https://img.shields.io/badge/Ubuntu-22.04%20%7C%2024.04%20%7C%20WSL2-E95420?style=flat-square&logo=ubuntu&logoColor=white" alt="Ubuntu 22.04 | 24.04 | WSL2" /></a>
<br />
<a href="#docker"><img src="https://img.shields.io/badge/Docker-supported-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker" /></a>
<a href="#google-colab"><img src="https://img.shields.io/badge/Colab-notebook-F9AB00?style=flat-square&logo=googlecolab&logoColor=white" alt="Google Colab" /></a>
<a href="https://huggingface.co/circlestone-labs/Anima"><img src="https://img.shields.io/badge/Model-Anima-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Model: Anima" /></a>
<a href="https://github.com/tdrussell/diffusion-pipe"><img src="https://img.shields.io/badge/Trainer-diffusion--pipe-6E56CF?style=flat-square" alt="Trainer: diffusion-pipe" /></a>
<a href="#代码结构"><img src="https://img.shields.io/badge/mypy-strict-2A6DB2?style=flat-square" alt="mypy strict" /></a>
<a href="#代码结构"><img src="https://img.shields.io/badge/tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" /></a>
</p>

</div>

从 Danbooru 下载图片、整理 caption、用 [diffusion-pipe](https://github.com/tdrussell/diffusion-pipe) 训练 Anima LoRA 的命令行工具。运行在 Ubuntu（原生或 WSL2）+ NVIDIA GPU 上。

| 环节 | 做什么 |
|---|---|
| **下载** | 按 tag 从 Hugging Face 镜像和 Danbooru CDN 取图，中断后可以续传 |
| **整理** | 在浏览器里定选图条件、去重、检查模型补的 tag、看分桶 |
| **训练** | 按步数训练，随时中断和续训；NaN 梯度自动跳过；Prodigy 自动估计学习率 |
| **观察** | 每一步的统计存成 `stats.csv` 并画成曲线；每次保存后用刚存的 LoRA 出预览图 |
| **搬运** | 数据集打包；训练输出和数据集经 Hugging Face 私有仓库中转，训练中可自动上传 |

典型流程：

```bash
llk -s 初音未来                  # 搜 tag，看帖子数和预估大小
llk -d hatsune_miku              # 下载到 datasets/hatsune_miku
llk --review hatsune_miku        # 在浏览器里整理数据集：定选图条件、去重、丢图、改 tag、看分桶
llk -p hatsune_miku              # 预览 caption
llk -t hatsune_miku              # 训练，结果在 output/
```

`llk --help` 列出全部选项。本文档的顺序：[安装](#安装) → [配置](#配置) → 按上面流程的各个命令 → [预设](#预设) → [在机器之间搬数据](#在机器之间搬数据) → [代码结构](#代码结构) → [更新日志](#更新日志)。

## 安装

三种方式任选其一：直接装在机器上（下面）、[Docker](#docker)、[Google Colab](#google-colab)。

前提：

- Ubuntu 22.04 / 24.04（原生或 WSL2），`git` 和 `curl`（`sudo apt install -y git curl`）
- NVIDIA 驱动 580 及以上（CUDA 13.0 的要求）。原生 Ubuntu 用 `sudo ubuntu-drivers install` 安装；WSL2 只需在 Windows 上装驱动，不要在 WSL 里装
- Anima 底模、Qwen3 0.6B 文本编码器、Qwen-Image VAE 三个模型文件（通常已在 ComfyUI 的 `models/` 下；没有的话用 [`./install_models.sh`](#下载模型install_modelssh) 下载）

```bash
git clone --recurse-submodules https://github.com/Zhou-London/loralake.git ~/loralake
cd ~/loralake
./install.sh
```

WSL 下仓库要放在 Linux 文件系统里（如 `~/loralake`），不要放在 `/mnt/c` 下，否则缓存和训练的读写会很慢。

`install.sh` 会依次：初始化 diffusion-pipe 子模块 → 没有 conda 时安装 [Miniforge](https://github.com/conda-forge/miniforge) 到 `~/miniforge3` → 创建 `loralake` 环境（Python 3.12、`cuda-nvcc` 13.0、PyTorch 2.14.0+cu130；系统里没有 `nvim` 时一并装上 conda-forge 的 neovim）→ 安装 diffusion-pipe 依赖和 `llk` → 从 `config.example` 生成 `config` → 检查 GPU 是否可用。脚本可重复运行，更新代码后再跑一次即可同步依赖。

- 依赖版本默认按 [env/constraints.txt](env/constraints.txt) 锁定（一套验证过能训练的组合）。想用 diffusion-pipe 依赖的最新版：`./install.sh --latest`。
- 环境名可用 `LORALAKE_ENV=xxx ./install.sh` 修改。
- 不想用 conda、已经有装好 CUDA 版 PyTorch 的 Python 时：`./install.sh --system`，直接装进当前 Python，沿用已有的 torch，不使用 `env/constraints.txt`。需要能找到 `nvcc`（deepspeed 导入时要用）。

之后每个新终端先激活环境再用：

```bash
conda activate loralake
llk --help
```

### Docker

装了 Docker 的机器可以不运行 `install.sh`，直接用打包好的镜像（Ubuntu 24.04 + Python 3.12 + PyTorch 2.14.0+cu130 和 FlashAttention-4，依赖版本同 [env/constraints.txt](env/constraints.txt)）。前提：NVIDIA 驱动 580 及以上、Docker、[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)。

构建并导出镜像包（构建前先 `git submodule update --init --recursive`）：

```bash
docker build -t loralake .
docker save loralake:latest | zstd -T0 -19 -o loralake.tar.zst
```

在目标机器上把 `loralake.tar.zst` 和 [compose.yaml](compose.yaml) 放进数据目录（仓库根目录本身就是），然后：

```bash
docker load -i loralake.tar.zst
docker compose up -d                  # 启动容器
docker compose exec loralake bash     # 进入容器，在里面运行 llk -t miku 等
```

- 放 `compose.yaml` 的目录就是[数据目录](#数据目录)，挂载到容器的 `/data`：`config`、`datasets/`、`derived/`、`output/`、自己的 `presets/` 都在这里。镜像里的内置预设（`default` 等）照常可用，同名的以数据目录里的为准。
- 本机设置写在同目录的 `.env` 里：
  - `LORALAKE_USER=1000:1000`：以普通用户运行（默认 root），生成的文件才属于自己。
  - `COMFY_MODELS_PATH=/path/to/ComfyUI/models`：模型目录，只读挂载到容器的 `/models`。不写时用数据目录下的 `models/`，在容器里运行 `bash /opt/loralake/install_models.sh` 下载到这里。
- 容器用 host 网络和宿主机的共享内存。`config` 里 `127.0.0.1` 的代理照常可用，`--review` 的页面照常在 `http://localhost:8765/` 打开。
- 停止并删除容器：`docker compose down`。数据都在挂载的目录里，不受影响。
- Colab 不能用 Docker，用下面的 Colab 方式。

### Google Colab

用 [colab.ipynb](colab.ipynb)：上传到 Colab（或在 Colab 里从 GitHub 打开），填好参数后按顺序运行（或「全部运行」）即可。

- 运行时类型选 L4 或更好的 GPU（A100 / H100）。T4（免费版）不支持 bf16，不适合训练。
- `install.sh` 检测到 Colab 会自动使用 `--system` 模式，沿用 Colab 自带的 PyTorch（若在 H100 上要用 `fa4`，把单元格里的 `INSTALL_FA4` 设为 `True`）。编写时（2026-11）Colab 的环境为 Ubuntu 24.04、Python 3.13、torch 2.14.1+cu130、驱动 580.82.07。
- 不挂载 Google Drive，全部在本地磁盘 `/content/loralake` 下运行：`config` 和预设各在一个单元格里（`HF_API_KEY` 留空时会读取环境变量或 Colab Secrets 里的 `HF_TOKEN`），运行即写入并校验；模型通过 [`install_models.sh`](#下载模型install_modelssh) 从 Hugging Face 拉取；数据集通过 [`llk --fetch`](#经-hugging-face-中转--upload----fetch) 从自己的 Hugging Face 私有仓库拉取（也保留了可选的 Danbooru 下载和在线 `--review` 单元格）。
- 预设默认开启 [`auto_upload`](#训练时自动上传auto_upload)，训练中每次保存都会把输出和训练状态同步到 `HF_REPO`，中断后可在新会话里自动拉取并 `llk --resume` 续训。
- 最后一格在 `llk --upload` 上传成功后会自动释放当前 Colab 会话（`runtime.unassign()`），避免空闲消耗计算单元；不想自动断开时把 `SHUTDOWN` 设为 `False`。

### 下载模型：`install_models.sh`

没有现成的 ComfyUI 模型时（比如新的服务器），用它从 Hugging Face 的 [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) 下载三个模型（共约 5.6GB），并把 `config` 里的 `ANIMA_DIT` / `ANIMA_QWEN3` / `ANIMA_VAE` 改成下载到的路径：

```bash
./install_models.sh                  # 下载到数据目录下的 models/
./install_models.sh --dir ~/ComfyUI/models   # 或者下载到指定目录（同样按 ComfyUI 的子目录放）
```

不需要激活 conda 环境，也不需要 HF token；会使用 `config` 里的 `PROXY`。已下载的文件会跳过，中断后重新运行会续传。模型是 CircleStone Labs 非商业许可。

## 配置

### 数据目录

本机的配置和全部数据都放在数据目录下，都不在 git 里。数据目录默认就是仓库根目录；Docker 下是放 `compose.yaml` 的目录（容器里的 `/data`，由环境变量 `LORALAKE_HOME` 指定）。

```
<数据目录>/
├── config               本机配置
├── presets/             预设（仓库里自带 default.yaml）
├── datasets/<数据集>/    下载的图片、tag、metadata.jsonl，以及 --review 的整理结果
├── derived/<数据集>/     可以随时重新生成的内容：训练视图和 latent 缓存（anima/）、整理页面的缩略图
├── output/<名字>/        训练输出
├── models/              install_models.sh 下载的模型（用 ComfyUI 的模型时没有）
└── .cache/              HF 镜像索引、查重模型、打标模型
```

### config

编辑数据目录下的 `config`（`KEY=VALUE`，`#` 开头为注释；模板见 [config.example](config.example)）。至少要填 `COMFY_MODELS_PATH` 或三个 `ANIMA_*`（`./install_models.sh` 会自动填 `ANIMA_*`），下载大数据集建议填 `HF_API_KEY`。

| 配置项 | 说明 | 默认 |
|---|---|---|
| `DANBOORU_LOGIN` / `DANBOORU_API_KEY` | Danbooru 用户名和 API key，需同时填写 | 匿名 |
| `HF_API_KEY` | Hugging Face token，用于 HF 镜像下载（需先在数据集页面同意访问条款）、`llk --upload`（需要 write 权限）和 `llk --fetch` | 读取环境变量 `HF_TOKEN` |
| `HF_REPO` | `llk --upload` / `--fetch` 使用的私有仓库（旧名 `HF_UPLOAD_REPO` 仍可用） | `<用户名>/loralake` |
| `PROXY` | HTTP 代理地址 | 无 |
| `DOWNLOAD_WORKERS` | Danbooru CDN 并发数 | 8 |
| `MIRROR_WORKERS` | HF 镜像并发数 | 32 |
| `DATASET_DIR` / `DERIVED_DIR` / `OUTPUT_DIR` | 数据集、训练视图、训练输出目录（相对路径以数据目录为准） | `datasets` / `derived` / `output` |
| `COMFY_MODELS_PATH` | ComfyUI 的 `models` 目录。原生 Linux 如 `~/ComfyUI/models`（写绝对路径），WSL 访问 Windows 上的 ComfyUI 如 `/mnt/c/Users/<用户名>/Documents/ComfyUI/models` | 无 |
| `ANIMA_DIT` / `ANIMA_QWEN3` / `ANIMA_VAE` | 直接指定底模、文本编码器、VAE 文件，不填则在 models 目录中自动查找 | 自动 |

## 搜索 tag：`-s` / `--search`

```bash
llk -s 初音未来
llk -s miku --limit 20
```

支持英文、日文、中文等别名，列出匹配的 tag、类别、帖子数、可下载图片数和预估大小。`--limit` 控制显示条数（默认 10）。

## 下载：`-d` / `--download`

```bash
llk -d hatsune_miku
llk -d hatsune_miku kimono            # 多个 tag 直接跟在后面，等同于搜索 "hatsune_miku kimono"
llk -d hatsune_miku --limit 500 -y
```

| 选项 | 说明 |
|---|---|
| `--include TAGS` | 只下载同时带有这些 tag 的帖子，逗号分隔 |
| `--exclude TAGS` | 跳过带有这些 tag 的帖子，逗号分隔（写不写 `-` 前缀都可以） |
| `--limit N` | 本次最多下载 N 张 |
| `--output DIR` | 保存目录，默认 `datasets/<tag>` |
| `--workers N` | 覆盖 `DOWNLOAD_WORKERS` |
| `--mirror` / `--no-mirror` | 强制启用 / 禁用 HF 镜像 |
| `-y` / `--yes` | 跳过确认 |

### 下载来源

1. **HF 镜像**：[nyanko-devs/danbooru2026](https://huggingface.co/datasets/nyanko-devs/danbooru2026)，配合 [petersunde/danbooru2026-index](https://huggingface.co/datasets/petersunde/danbooru2026-index) 的偏移索引按帖子 id 取图，覆盖到 id 11,786,128。镜像图片是 WebP（质量 95），超过 4MP 的图被缩到 4MP。
   - 需要填写 `HF_API_KEY`。首次使用会下载约 80MB 索引，缓存在 `.cache/`。
   - 默认只在计划下载 200 张以上时启用，`--mirror` 可强制启用。
2. **Danbooru CDN**：镜像没有的图（更新的帖子、镜像缺失的图）从 CDN 补。
   - 需要从 CDN 下载的少于 150 张时全速下载；150 张及以上时按每秒 2.5 个请求限速，避免频繁撞到限流。
   - 被限流时会自动暂停 60 秒后继续。

所有图片最终都保存为 WebP：CDN 下载的原图校验 md5 后转码（质量 95，保留透明通道）。

### include / exclude 的处理方式

Danbooru 每次搜索能带的 tag 数有限（Member 账号 2 个，`id:`、`rating:` 不占名额）。llk 会先用满服务端名额：优先放最少见的 include，其次是覆盖面最大的 exclude。剩下的在本地按每个帖子自带的 tag 过滤，不会多发请求，被滤掉的图也不会下载。开始前会显示实际的服务端搜索和本地过滤条件。

下载阶段的过滤适合宏观筛选（比如只要 solo、不要 comic）；画质、AI 图等细粒度排除放在 `--review` 阶段的 `exclude_images` 做。

### 保存内容

```
datasets/<tag>/
├── danbooru_<id>.webp     图片
├── danbooru_<id>.txt      原始 tag 列表
├── metadata.jsonl         每张图的元数据（tag、评级、尺寸、父帖、来源 mirror/cdn 等）
├── review.json            llk --review 的整理结果（整理过才有，见下文）
├── .dedup_cache.json      查重的哈希缓存（查过重才有，可以删除）
├── .dedup_embeddings.npz  查重的画面特征缓存（--review 过才有，可以删除）
└── .tagger_cache.json     补标的预测缓存（--review 过才有，可以删除）
```

中断或有失败时重新运行同一命令即可继续，已下载的会跳过。有失败项时退出码为 2。

## 整理数据集：`--review`

```bash
llk --review hatsune_miku
llk --review hatsune_miku -c style --include-images solo --exclude-images lowres,sketch
```

在本机启动一个页面（默认 <http://localhost:8765/>，端口被占用时自动顺延，也可用 `--port` 指定），WSL 下直接用 Windows 的浏览器打开。修改实时保存到 `datasets/<tag>/review.json`，完成后在终端按 Ctrl+C 退出。

**页面上留下的图片就是 `-t` 训练用的图片。** 决定选图的选项在这一步生效，并和整理结果一起记在 `review.json` 里；之后的 `-p` 和 `-t` 沿用它们，不再看预设和命令行里的这几项（不一样时会提示一句）。没 `--review` 过的数据集，`-p` 和 `-t` 仍按预设选图。

选图的两个条件（只包含 / 排除）可以直接在页面上改。预设里的 `include_images` 和 `exclude_images` 只是第一次 `--review` 时的初始值；之后再运行 `--review`，用的是上次页面上留下的条件，预设里的不再生效（不一样时会提示一句）。命令行的 `--include-images` / `--exclude-images` 会替换页面上的那一项。去重和补标的开关每次 `--review` 都按预设和命令行来。

| 选项 | 说明 | 预设里的键 | 内置默认 |
|---|---|---|---|
| `-c` / `--config PRESET` | 使用 `presets/` 下的预设或指定 YAML 文件 | | `presets/default.yaml` |
| `--include-images TAGS` | 只有同时带有这些 tag 的图片参与训练，逗号分隔，可用 `*` 通配 | `preprocess.include_images` | 无 |
| `--exclude-images TAGS` | 带有其中任何一个 tag 的图片不参与训练，逗号分隔，可用 `*` 通配 | `preprocess.exclude_images` | 无 |
| `--dedup` / `--no-dedup` | 开启 / 关闭去重 | `preprocess.dedup` | 开 |
| | 用不用模型补的 tag（见下文「补标」） | `preprocess.add_missing_tags` | 开 |
| `--micro-batch-size-per-gpu N` | batch 大小，只用来算分桶，不记进 `review.json` | `train.micro_batch_size_per_gpu` | 4 |
| | 每个 epoch 每张图用几次、有哪几个分辨率，同样只用来算分桶（见下文「[分桶和重复](#分桶和重复)」） | `train.dataset.num_repeats`、`train.dataset.cache_shuffle_num`、`train.dataset.resolutions` | `auto`、0、1024 |

页面顶部按处理的顺序排着四个步骤，点一下切换。步骤名后面的红色数字是还要处理的数量（待确认的重复组、凑不满 batch 的零头），「图片」后面的数字是现在保留的张数；预设里关掉的步骤是灰的。第一次打开时停在有红色数字的那一步，之后记住上次看的步骤。快捷键标在对应的按钮上。

1. **去重**：逐组比较疑似重复的图片，丢弃不要的后点「确认」（或按 Enter，方向键上下在组之间跳）。每组上方标出归到一起的原因（父子帖 / 画面几乎相同 / 画面相似），分辨率最高的一张加粗，下方列出 `textless version`、`watermark` 等有助于判断的 tag。筛选里可以切到「全部」回看确认过的组，或切到「自动去除」看哪些图被当成同一张图去掉了、留下的是哪一张。
2. **补标**：检查模型补上的 tag（见下文「补标」）。左边按出现次数列出补上的 tag，点一个，右边就是补了这个 tag 的图片，模型把握最低的排在最前，缩略图左下角是把握的百分比。不对的按 X（或点缩略图右上角的按钮）标成「不要」，再按一次恢复；整个 tag 都不想要时点「这些都不要」。不选 tag 时显示所有补过 tag 的图片和各自补了几个。这一步只显示没丢弃的图片。
3. **图片**：图片分成互不重叠的两块。左边的筛选（可选 / 保留 / 丢弃 / 改过 tag）看的是这一步可选的图片，每张要么保留要么丢弃。工具栏最右边的「已排除」单独看前面的步骤已经定下不用的图片：不符合选图条件的，和在「去重」步骤里丢掉的，缩略图左下角写着原因。左边按出现次数列出所有图片上的 tag（帖子原有的和模型补的合在一起），点一个只看带这个 tag 的图片，再点一次或点「全部 tag」取消；列表顶部的输入框按名字筛选列表。图片上方是选图的条件（见下文「选图的条件」）；已排除的图片不参与训练，也不出现在「补标」和「分桶」里。
4. **分桶**：按训练时的分桶列出留下的图片（见下文「[分桶和重复](#分桶和重复)」），每个桶前面画着它的形状，写着宽高比和张数，右边是训练时的宽高（每个分辨率一个）。预设的 `num_repeats` 是 `auto`（默认）时不会丢图，这一步只用来看每个桶里是什么。`num_repeats` 写成固定的数、凑不满 batch 时，桶名后面画出凑不满的那个 batch：一格是一个位置，实心的是被截掉的，空心的是还差的。这时可以自己决定去掉或补上哪几张：在有零头的桶里丢弃几张，或者把筛选切到「连同丢弃的」恢复几张。每次改动后都按留下的图片重新分桶，桶的划分可能跟着变。

#### 选图的条件

「图片」步骤上方有两组 tag，改动立刻生效并保存，「分桶」等步骤跟着重算：

- **只包含**：图片要同时带有这里的每一个 tag 才参与训练。
- **排除**：图片带有这里的任何一个 tag 就不参与训练。

每个 tag 后面的数字是带这个 tag 的图片数，点 tag 名看这些图，点 × 去掉这个条件。

添加条件有两个入口：

- **左边的 tag 列表**：鼠标移到一行上，右边出现绿色的「+」和红色的「−」，点「+」加进「只包含」，点「−」加进「排除」。已经在条件里的 tag 在列表里是绿色或红色的，再点一次那个按钮就移出。
- **搜索框**：输入 `solo -chibi`，看到的就是条件生效后会留下的图，点搜索框里的「设为条件」，`solo` 进「只包含」，`chibi` 进「排除」。带 `*` 通配的条件从这里加，比如 `*_(azur_lane)` 匹配任何以它结尾的 tag，用来表达「这几个 tag 有一个就行」。

不符合条件的图片，缩略图左下角红底写着它带的被排除的 tag，或「缺 xxx」。选中它，面板里被排除的 tag 标成红色并排在最前，删掉它（模型补的就标成「不要」）这张图就留下了；缺的 tag 以虚线的「+ tag」列在最上面，点一下补上。

条件是规则，以后新下载的图片、改过 tag 的图片都会重新判断。

#### 手动选图

可选的图片默认全部保留，逐张按 D 丢弃不要的。想反过来「只留我选的」，点筛选右边的「反选」：保留和丢弃互换，于是全部变成丢弃，再逐张按 D 把要的恢复回来。「反选」只动可选的图片，已排除的不受影响；在列表里选了 tag 或搜索框里有内容时，只反选符合的那些（按钮上的数字就是会被反选的张数）。页面底部可以撤销。旁边的「重置」把这些图片里丢弃的全部恢复，回到全部保留的状态，后面的数字是会恢复的张数。

在「去重」步骤里丢弃的图片记为重复，归在「已排除」里；在那里按 D 可以恢复。在其他步骤丢弃的都是手动丢弃。以前整理过的数据集没有记原因，已丢弃并且属于某个疑似重复组的图片算作重复。

四个步骤共用下面这些操作：

- **搜索**：右上角的搜索框按 tag 筛选当前步骤里的图片（空格分隔多个，`-tag` 排除，支持 `*` 通配和帖子 id），按 `/` 跳到搜索框。
- **选中**：单击选中，Ctrl 单击多选，Shift 单击或 Shift+方向键连选，Ctrl+A 全选当前筛选结果。
- **丢弃**：按 D（或 Delete）、点面板上的按钮或缩略图右上角的按钮，丢弃 / 恢复选中的图片。单张时丢弃后自动跳到下一张。
- **改 tag**：右侧面板显示选中图片的 tag。帖子的 tag 按类别分行：单击 tag 到「图片」步骤里搜索同 tag 的图片，× 删除，输入框添加（可用 `artist:`、`character:` 等前缀指定类别）。模型补的 tag 单独排在最后一行（青色）：× 标成「不要」（划掉后可以点 ↩ 恢复），单击跳到「补标」步骤里看这个 tag。多选时对所有选中图片生效，只有部分图片有的 tag 显示数量，点 + 补全到全部。
- **大图**：双击或按空格查看原图，方向键切换，Esc 关闭。

去重分两步。Danbooru 上同一张插画常常有好几份：不同尺寸的重传、去字版、加了 logo 或标题的封面、表情差分、去背景版等，重复的图会让 LoRA 过拟合到那几张构图上。

1. **自动去除**：256 位感知哈希（pHash）相近、宽高比相同，并且缩小后逐块比较几乎没有差别的图片，视为同一张图（缩放、重新编码、轻微调色），只保留像素最多的一张。这一步只处理非常确定的情况，被去除的图不参与后面的步骤，只在「去重」步骤的「自动去除」里可以回看。
2. **人工确认**：其余有关联的图片按组列出，确认前全部保留。归组有三个依据，任何一个成立就归到一组：
   - **父子帖**：Danbooru 上挂在同一个父帖下的帖子（差分、去字版、裁切、同一套图）。下载时记在 `metadata.jsonl` 里，旧数据集第一次 `--review` 时会向 Danbooru 补查一次。
   - **画面几乎相同**：pHash 距离在 80 以内（共 256 位），如加了 logo 或签名、表情差分、去背景。
   - **画面相似**：用拷贝检测模型 [SSCD](https://github.com/facebookresearch/sscd-copy-detection)（`sscd_disc_large`）提取特征，找出哈希认不出、Danbooru 上也没挂父子帖的裁切、重新排版和改动较大的版本。同一个画师的图彼此本来就像，所以比的不是相似度本身，而是它比两张图各自「第 10 像的图」高出多少；两张图各自已有父子帖亲属时，不会只因为画面相似被并成一组。

   父子帖不一定是重复（也可能是同一套图里的不同图），画面相似也会列出少量只是模板或构图相同的图，点「确认」跳过即可。预处理和训练时会提示待确认的组数。只剩一张没丢弃也没被排除的组自动算作已确认；新下载的图片和已确认的图片有关联时，所在的组会重新变成待确认。

画面特征只在 `--review` 时提取（有显卡用显卡，几百张图十秒左右；显存不够或没有显卡时改用 CPU，要慢不少），结果缓存在数据集目录里，预处理和训练只读缓存。模型约 178MB，第一次用到时下载到 `.cache/sscd/`。查不到父子帖、下载不了模型或环境里没有 PyTorch 时会给出提示，然后按剩下的依据查重。训练用哪些图只取决于自动去除、选图的两个条件和你在页面上丢弃的图，待确认的组不影响训练。自动去除在排除之前做：一张图被排除时，和它像素相同的副本也不会用。预设里 `dedup: false` 时不查重，「去重」步骤是空的。

改过的 tag 会替换 `metadata.jsonl` 里的 tag，参与选图条件的判断和 caption 生成；在面板上点「还原 tag」恢复原样。模型补的 tag 不算在里面，要不要是另外记的（见下文「补标」）。缩略图缓存在 `derived/<tag>/.thumbs/`。

Colab 上在同一个单元格里先运行 `from google.colab import output; output.serve_kernel_port_as_window(8765)`，再运行 `!llk --review <数据集>`，点击输出的链接打开页面；完成后中断该单元格。

### 补标

Danbooru 的 tag 经常漏标，漏掉的内容训练时会被当成画风学进去。`--review` 启动时用 [PixAI Tagger v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0) 给每张图预测一遍 tag，把模型有把握（置信度 0.5 以上）而帖子上没有的 general 类 tag 补上：

- 只补，不删也不改帖子原有的 tag；角色、作品、画师、评级不用模型的结果。
- 人数类的 tag（`1girl`、`solo`、`multiple girls` 等）不补。
- 帖子上已经标了发色或瞳色时，不再补另一种发色、瞳色。
- 模型的词表停在 2026 年 5 月。补上的 tag 会向 Danbooru 核对一次：之后改了名的换成现在的名字，停用的不补。

补上的 tag 在页面的「补标」步骤里逐个检查，也列在右侧面板的最后一行；标成「不要」的记在 `review.json` 里，不再补到那张图上，随时可以恢复。你手动加上的 tag 不会重复补，手动删掉的帖子 tag 也不会被模型补回来。补上的 tag 在 caption 里排在原有的 general tag 之后，同样参与选图的条件和 `remove_tags`。

预测只在 `--review` 时做，结果缓存在数据集目录里，预处理和训练只读缓存，还没预测过的图片会给出提示。模型约 2GB，第一次用到时下载到 `.cache/pixai_tagger/`，中断后重新运行会续传。RTX 5090 上每张图约 0.07 秒，占用显存约 2GB；没有显卡时用 CPU，会慢很多。显存不够、下载不了模型或环境里没有 PyTorch 时会给出提示，没补完的图片只用原来的 tag。预设里写 `add_missing_tags: false` 可以关掉；有这个功能之前开始的训练，续训时保持不补。

## 预处理：`-p` / `--preprocess`

```bash
llk -p hatsune_miku                                   # 随机预览 5 条 caption
llk -p hatsune_miku --limit 10                        # 预览 10 条
llk -p hatsune_miku --output derived/hatsune_miku/anima   # 生成训练视图
```

用 `--review` 留下的图片和 tag（包括补上的 tag）生成 Anima 格式的 caption。不带 `--output` 时只预览；带 `--output` 时把选中的图片以硬链接（不支持时复制）放到视图目录，并写入 caption。训练时会自动做这一步，单独运行主要是为了先看一眼 caption。

| 选项 | 说明 |
|---|---|
| `-c` / `--config PRESET` | 使用 `presets/` 下的预设或指定 YAML 文件，默认 `presets/default.yaml` |
| `--trigger TEXT` | 触发词，放在 caption 最前面 |
| `--remove-tags TAGS` | 从 caption 中去掉的 tag，逗号分隔 |
| `--include-images TAGS`、`--exclude-images TAGS`、`--dedup` / `--no-dedup` | 选图的选项，只对没 `--review` 过的数据集生效（见上文「[整理数据集](#整理数据集--review)」） |

## 训练：`-t` / `--train`

```bash
llk -t hatsune_miku
llk -t hatsune_miku --trigger miku --max-steps 1500 --name miku_v1
```

自动生成训练视图和 diffusion-pipe 配置，然后开始训练。开始前会显示图片数、训练量、分桶等，确认后才开始。

| 选项 | 说明 | 预设里的键 | 内置默认 |
|---|---|---|---|
| `--name NAME` | 输出目录名 | | `<数据集>_<时间>` |
| `--rank N` | LoRA rank | `adapter.rank` | 32 |
| `--lr X` | 学习率；优化器是 Prodigy 时不能用（见「[自动估计学习率](#自动估计学习率prodigy)」） | `optimizer.lr` | 2e-5 |
| `--max-steps N` | 训练的总步数（一步是一个 batch 的一次权重更新） | `max_steps` | 2000 |
| `--micro-batch-size-per-gpu N` | batch 大小 | `micro_batch_size_per_gpu` | 4 |
| `--resolutions N[,N...]` | 训练分辨率，逗号分隔（如 `768,1024`）；写几个，每个 epoch 就按每个分辨率把所有图各过一遍（见下文「[分桶和重复](#分桶和重复)」） | `dataset.resolutions` | 1024 |
| `--save-every-n-steps N` | 每 N 步保存一次 LoRA 和训练状态 | `save_every_n_steps` | 200 |
| `--activation-checkpointing` / `--no-activation-checkpointing` | 激活检查点 | `activation_checkpointing` | 开 |
| `--attention-backend NAME` | 注意力后端：`flash`、`cudnn` 或 `fa4`（见下文） | `attention_backend` | `flash` |
| `--auto-upload` / `--no-auto-upload` | 每次保存后自动上传训练输出（见下文） | `auto_upload` | 关 |
| `-y` / `--yes` | 跳过确认 | | |

优先级：命令行参数 > [预设](#预设)（默认 `presets/default.yaml`）> 内置默认。预处理的选项（`-c`、`--trigger`、`--remove-tags`）同样适用于训练；选图的选项（`--include-images`、`--exclude-images`、`--dedup`/`--no-dedup`）在 `--review` 时定下，训练沿用，只有没 `--review` 过的数据集才按训练时给的选图。

### 训练输出

```
output/<name>/
├── <name>.safetensors           练完全部步数的 LoRA（本身就是 ComfyUI 格式）
├── <name>-<步数>.safetensors    中间各次保存的 LoRA，训练中每保存一次就多一个
├── samples/                     各次保存的 LoRA 出的预览图（`sample_count` 大于 0 时才有）
├── stats.csv / <指标>.png       每一步的统计和画出来的曲线（loss.png、grad_norm.png，用 Prodigy 时还有 prodigy_d.png），每次保存时更新（见下文「[训练统计和曲线](#训练统计和曲线visual)」）
├── run.json                     本次用到的全部设置，续训时沿用
├── train.log                    diffusion-pipe 的完整输出
├── dataset.toml / train.toml    生成的 diffusion-pipe 配置
└── checkpoints/                 训练状态（训练成功后删掉）、配置副本、TensorBoard 日志、NaN 记录
```

latent 和文本缓存在训练视图目录（`derived/<数据集>/anima/`）的 `cache/` 下。选中的图片、caption 和分桶都没变时，再次训练直接用缓存，不重新编码；变了的桶会重新编码（几百张图一分钟左右）。latent 每个分辨率各存一份，文本缓存各分辨率共用，所以加一个分辨率只多编码这一份 latent。分桶或分辨率变了以后不再用到的缓存，下次开始训练时自动清掉（另一个训练正在用这个数据集时不清）。LLM adapter 默认不参与训练（`model.llm_adapter_lr: 0`，Anima 作者的建议，与官方示例一致）。底模、Qwen3 文本编码器和 VAE 默认在 ComfyUI 的 `models/diffusion_models`、`models/text_encoders`、`models/vae` 下查找。

### 分桶和重复

diffusion-pipe 按宽高比分桶，同一个桶里的图片才能组成 batch。llk 读取每张图的实际尺寸，按 diffusion-pipe 的分桶规则（进入 log 空间中最近的宽高比）模拟，选出最多 9 个宽高比写入 `dataset.toml` 的 `ar_buckets`，使被裁掉的面积和用得不好的图片（见下）加起来最少。

每个桶的长度是「图片数 × `num_repeats` × `cache_shuffle_num`」，diffusion-pipe 把它截到 batch 的整数倍，截掉的零头就是丢掉的图。这两个键都在预设的 `train.dataset` 下，原样写进 `dataset.toml`：

| 键 | 作用 | 取值 | 内置默认 |
|---|---|---|---|
| `num_repeats` | 每个 epoch 把每张图用这么多次 | 整数，或 `auto` | `auto` |
| `cache_shuffle_num` | 给每张图的 caption 生成这么多种打乱 tag 顺序的版本，每个 epoch 各用一次；0 是不打乱 | 整数，或 `auto`（等于 batch 大小） | 0 |

- **两者相乘**：`cache_shuffle_num: 4` 加 `num_repeats: 4` 是每个 epoch 每张图 16 次。乘积是 batch 的倍数时任何桶都不会有零头。
- **`num_repeats: auto`** 取刚好做到这一点的最小值：不打乱时等于 batch 大小；`cache_shuffle_num` 已经是 batch 的倍数时是 1，不会再翻一遍。
- **乘积是 1 时**（`num_repeats: 1`、不打乱），零头是固定的同一批图，整个训练都用不上；乘积大于 1 但不是 batch 的倍数时，零头是有几张图每个 epoch 少用几次。
- **不足一个 batch 的桶**在不丢图时会让同一张图在一个 batch 里出现多次，所以分桶时把这样的桶和丢图算成一样的代价，尽量并到相邻的桶里。
- **`cache_shuffle_num` 打乱的是整条 caption**，触发词、画师、角色这些也不再固定在前面；每种顺序各编码一次文本，改它会让 latent 和文本缓存重新生成。`num_repeats` 不影响缓存。
- **多个分辨率**：`resolutions` 写了几个，每个桶在每个分辨率下就各有一份，每份都是这个桶的全部图片，各自截到 batch 的整数倍，一个 batch 里的图分辨率相同。每个 epoch 每张图的次数因此再乘上分辨率的个数，一个 epoch 的步数也成倍增加；`num_repeats: auto` 的取值不变。最多写 3 个（diffusion-pipe 的上限），彼此至少差 16。每份的宽高是「面积等于分辨率的平方、两边取 16 的倍数」，比如 2:3 的桶在 1024 下是 832×1248，在 512 下是 416×624。
- **epoch 变长**：diffusion-pipe 的一个 epoch 是把每张图用完上面的次数，步数相应变多。llk 按 `max_steps` 训练，开始前显示的「每张图约用多少次」已经换算过。

`--review` 页面的「分桶」步骤按同样的规则实时显示每个桶；有零头时可以在那里自己决定去掉或补上哪几张，训练开始前也会提示。这两个键成为设置之前开始的训练，续训时仍按 `num_repeats: 1` 跑。

### 中断和续训：`-r` / `--resume`

```bash
llk --resume miku_v1
```

训练中每次保存的 LoRA 会马上放到 `output/<name>/`，不用等训练结束就能拿去试；可以随时按 Ctrl+C 中断。训练状态（优化器、数据进度）和 LoRA 一起每 `save_every_n_steps` 步保存一次，只保留最新一份；中断后用 `--resume <name>` 从最近一次保存的状态继续，最多重练这么多步。续训沿用 `run.json` 里的全部设置，不能再改 `--max-steps`、`--lr` 等选项；数据集、筛选结果或底模和开始时不同则拒绝续训。训练成功结束后会删掉训练状态。

### 训练统计和曲线：`visual`

进度条上的 loss 是最近若干步的平均，写成「近 N 步 loss」。单步的 loss 主要随这一步抽到的时间步（噪声强度）跳动，相差几倍都正常，平均之后才看得出走向。

每次保存 LoRA 时，llk 把到这一步为止的统计写到 `output/<name>/` 下，训练结束、中断或失败时再写一次；开了 `auto_upload` 时和 LoRA 一起上传：

- `stats.csv`：一步一行，列是 `step` 和训练时记录的各个指标：`epoch`、`loss`、`grad_norm`（梯度范数）、`timestep`（这一步 batch 里各个样本时间步的平均，0～1，越大噪声越强）、`skipped`（1 表示这一步梯度出现 NaN/inf、没有更新权重）；优化器是 Prodigy 时还有 `prodigy_d`（它估计的步长）。单步的 loss 和梯度范数主要随 `timestep` 变，比较两段训练时按它分组再比，比直接比平均干净。想换一种平滑方式或者和别的训练对比，用这份数据自己画。
- `loss.png`：浅色是每一步的 loss，深色是近 N 步的平均，N 写在图例里。整条曲线都按画图时的 N 平均，最右端就是进度条上的数；所以后面保存的图里，前面那段曲线会比当时画的更平。纵轴只包住单步值中间 90% 的范围，跳得更高或更低的画到图框为止。
- `grad_norm.png`：每一步裁剪之前的梯度范数，同样是浅色的单步值和深色的近 N 步平均。偶尔的一步会比平时大十倍以上，这些尖峰正是要看的，所以纵轴是对数的，每一步都画在图里，不截掉。红色虚线是梯度裁剪的阈值（1.0）：超过它的那几步，梯度被按比例缩小到 1.0 再更新权重。最大的一步还不到阈值的十分之一时不画这条线。梯度是 NaN/inf 的那一步（见「[出现 NaN 时](#出现-nan-时)」）在图上是空的。
- `prodigy_d.png`：只有优化器是 Prodigy 时才有，是它估计的步长 d，对数纵轴（见「[自动估计学习率](#自动估计学习率prodigy)」）。

画哪些图、怎么平均，在预设的 `visual` 一节里设：

| 键 | 作用 | 内置默认 |
|---|---|---|
| `charts` | 画哪些指标，每个指标一张 `<指标>.png`；`stats.csv` 里除 `step` 以外的列都可以写；写 `[]` 就只存 `stats.csv`；这次训练没有记录的指标不出图 | `[loss, grad_norm, prodigy_d]` |
| `average_fraction` | 平均的窗口 N 占已记录步数的比例（0～1）。调大更平，调小反应更快 | 0.1 |
| `average_min_steps` | N 最少是多少步；上一项写 0 时就是固定取这么多步 | 10 |

按默认值，练到 200 步时 N 是 20，练到 2,000 步时是 200，训练越长曲线越平。这一节只影响进度条和图，不影响训练和 `stats.csv`；和其他设置一样记在 `run.json` 里，续训时沿用。

续训时接着保存点之前的记录往下记，曲线是连续的；有这个功能之前开始的训练，续训后的曲线从续训那一步开始。loss 降不降只说明训练有没有出问题，画得好不好还是要看预览图。

### 逐步日志：`train.log`

`train.log` 里每一步有一行 `[loralake] step`，形如：

```
[loralake] step 1200 epoch 3 loss 0.0834 grad_norm 0.0412 lora_max 0.118 d 3.2e-05 t 0.512,0.087,0.933,0.401 images danbooru_1234567,danbooru_2345678,uncond,danbooru_3456789
```

依次是步数、epoch、loss、裁剪之前的梯度范数、LoRA 权重最大值、Prodigy 估计的步长（`d`，只有优化器是 Prodigy 时才有），以及 batch 里每个样本的时间步（`t`）和图片（`images`，图片的文件名，不带扩展名）。

- `t` 和 `images` 两栏都用逗号隔开、顺序相同，可以查某一步的尖峰对应哪几张图。
- 按 `uncond_fraction` 去掉了 caption 的样本，diffusion-pipe 不再带着它是哪张图，图片一栏写的是 `uncond`。
- 日志开头有一行是这次的随机种子，设置环境变量 `LORALAKE_SEED=<种子>` 再训练可以复现同样的随机数。

### 训练中出预览图：`sample_count`

在预设的 `train` 里把 `sample_count` 设成大于 0 的数，每次保存 LoRA 后 llk 会另起一个进程，用刚保存的 LoRA 出这么多张图，放在 `output/<name>/samples/` 下，文件名是 `<LoRA 文件名>-<序号>.png`（如 `miku_v1-000400-1.png`）；练完后的最终 LoRA 也会出一组。开了 `auto_upload` 时图出完会一并上传。

- 出图用的是 diffusion-pipe 自带的 ComfyUI，采样器 er_sde、`sample_steps` 步、CFG `sample_cfg`，和在 ComfyUI 里用同样参数出的图一致。
- 正向提示词写在 `sample_prompts` 里，轮流使用；不写就从训练集的 caption 里固定挑几条。`sample_positive` 是加在每条正向提示词前面的共用部分，用来放质量词。负向提示词写在 `sample_negative` 里，所有图共用，默认是 Anima 模型卡推荐的那一条。这两项留空就是不用。
- 每张图的种子写在 `sample_seeds` 里（如 `[1, 2, 3, 4]`，个数要和 `sample_count` 一样），不写就是 1, 2, 3, ...。提示词和种子在各次保存之间不变，可以直接对比不同步数的效果。
- 图的宽高取训练集里图片最多的那个宽高比，面积和训练分辨率一样；写了多个分辨率时按最大的那个。
- `sample_pause`（默认开）：出图时训练停在两步之间等着，并把缓存的显存让出来，这次保存的图出完再继续，出图和训练不抢显存。关掉就是两边同时进行，会多占一份底模的显存、互相拖慢。
- 显存不够等原因出图失败时只提示，不影响训练，日志在 `samples/sample.log`；训练最多等「120 秒 + 每张图 60 秒」，超时就自己继续。
- `sample_preload`（默认开）：训练一开始就把出图用的底模、文本编码器和 VAE 加载好并一直留着，每次保存不用重新加载（实测每次省下约 20 秒）。模型常驻内存（约 6 GB），只在出图的那一会儿占显存，出完就退回内存，把显存让给训练。内存紧张（比如 Colab）时可以关掉，改成每次出图临时加载、出完释放。

### 训练时自动上传：`auto_upload`

在预设的 `train` 里写 `auto_upload: true`（或者训练时加 `--auto-upload`），每次保存 LoRA 和训练状态（每 `save_every_n_steps` 步）后，llk 会在后台把整个训练输出目录同步到 `HF_REPO` 的 `output/<name>/`，效果和 [`llk --upload <name>`](#经-hugging-face-中转--upload----fetch) 相同，训练不用停下来等上传。中途保存的 LoRA 在仓库里就是 `output/<name>/<name>-<步数>.safetensors`，可以直接下载使用。训练结束后会再上传一次最终结果（整理好的 LoRA，删掉训练状态）。在计算中心训练时，中途断掉也能用 `llk --fetch <name>` 取回最近一次保存的结果，在别的机器上 `llk --resume` 续训。

- 开始训练前会先连接 Hugging Face，检查 `HF_API_KEY`（需要 write 权限）；连不上就不开始训练，用 `--no-auto-upload` 关掉即可。
- 上传失败（比如网络断了）只会提示，不影响训练，下次保存后会再同步一次。上一次还没传完又保存了，会等它传完再传最新的。
- 按 Ctrl+C 中断训练时不会再上传，需要的话手动运行 `llk --upload <name>`。训练失败时，会把当时的结果上传上去。
- 续训沿用开始训练时的设置，也可以用 `--auto-upload` / `--no-auto-upload` 改。续训时能改的选项只有它和 `--attention-backend`。
- 上传前会先在 `output/.hf-upload/` 下做一份快照（大文件用硬链接，基本不占空间），上传完删掉。

### 出现 NaN 时

偶尔某一步的计算会溢出，得到 NaN/inf 梯度；如果让它更新权重，LoRA 的全部权重都会变成 NaN，之后保存的 LoRA 画出来全黑。所以每一步在更新权重之前都会检查梯度，一旦出现 NaN/inf：

- 跳过这一步的更新，训练接着跑。权重、优化器的动量都不动，也不做权重衰减；步数和学习率照常往前走，相当于这一步的 batch 没有参与训练。
- `train.log` 里多一行 `[loralake] skipped step <步数>`，进度条上显示「NaN 跳过 N 步」，训练结束时终端里报一共跳过了多少步。
- `output/<name>/checkpoints/nan_events/` 下多一个 `.json`，记着步数、时间步 t、loss、这一步用到的图片和梯度出问题的层。
- 连续 10 步都是 NaN/inf 时停止训练：那说明权重或设置出了问题，接着跑只是空转。这时权重还是好的，可以 `llk --resume <name>` 从最近一次保存的训练状态继续，比如换一个 `--attention-backend`。

已知的一个来源是 PyTorch 在 H100/H200/B200/B300 上默认使用的 cuDNN 注意力后端，它的反向传播偶尔会算出 NaN（[pytorch/pytorch#196678](https://github.com/pytorch/pytorch/issues/196678)）。默认的 `attention_backend: flash` 把它关掉，改用 flash attention，`train.log` 开头有一行「注意力后端: flash」。

### 自动估计学习率：Prodigy

预设里把 `optimizer.type` 写成 `Prodigy`、`adapter.dtype` 写成 `float32`，学习率就不用自己试了：它从一个很小的步长（1e-6）起步，在训练中估计合适的步长 d。用的是 diffusion-pipe 从 [pytorch_optimizer](https://github.com/kozistr/pytorch_optimizer) 里取的实现，估计步长和更新权重的公式与[官方的 Prodigy](https://github.com/konstmish/prodigy) 一致。

- `optimizer.lr` 不起作用，llk 传给它的学习率固定是 1（作者的建议），命令行也不能再加 `--lr`。觉得学得太猛或太慢，改 `optimizer.d_coef`：估计出来的步长乘上它，比如 0.5 或 2。
- `warmup_steps` 可以设 0，留着也行：llk 总是打开 `safeguard_warmup`，预热不会让它把步长估大。同时打开的还有 `bias_correction`，这两项加上 `weight_decay: 0.01` 是作者对训练扩散模型的建议。
- `model.llm_adapter_lr` 必须是 0：它对所有参数用同一个步长，不能给 LLM adapter 单独设学习率。
- `adapter.dtype` 必须是 `float32`，写 `bfloat16` 会报错。别的几个优化器带 Kahan 补偿，bf16 权重上很小的更新不会被舍入掉；Prodigy 没有。
- 进度条上多一项 `d`，`stats.csv` 多一列 `prodigy_d`，并画成 `prodigy_d.png`。d 乘上学习率（1，预热期间更小）就是实际的步长，可以和手动设学习率时的 `optimizer.lr` 比较。
- 梯度裁剪、NaN 时跳过更新、续训都和别的优化器一样；d 随训练状态一起保存。

### 注意力后端：`attention_backend`

Anima 的注意力都经过 PyTorch 的 `scaled_dot_product_attention`，由哪个实现来算可以在预设的 `train` 里用 `attention_backend` 选，也可以在训练或续训时加 `--attention-backend`：

| 取值 | 实现 | 能用的显卡 | 说明 |
|---|---|---|---|
| `flash`（默认） | PyTorch 内置的 FlashAttention-2 | 都能用 | 一直在用的后端 |
| `cudnn` | cuDNN | A100、RTX 30 及更新的显卡 | 有上面说的 NaN 梯度问题，碰上的那一步会被跳过 |
| `fa4` | [FlashAttention-4](https://github.com/Dao-AILab/flash-attention)（`flash-attn-4` 包） | 只有 H100/H200、B200/B300 | 包还是预发布版；kernel 在第一次用到时现场编译 |

- 选 `cudnn` 或 `fa4` 时，加载模型之前会先只用这个后端按 DiT 自注意力的形状（bf16、没有 mask）跑一次前向和反向。这张显卡或这套版本跑不了的话，训练在最开始几秒就停下，`train.log` 里写着原因；把 `attention_backend` 改回 `flash` 即可。
- 选中的后端排在第一位，它处理不了的调用（比如带 mask 的）由 PyTorch 按原来的顺序交给其他后端。
- 训练中途某个后端出了问题，可以换一个后端续训：`llk --resume <name> --attention-backend flash`。`run.json` 里记的还是开始训练时的后端，以后每次续训都要带上这个参数。
- `fa4` 需要 `flash-attn-4`。Docker 镜像里已经装了；用 `install.sh` 装的环境要自己装：`pip install -e '.[fa4]' -c env/constraints.txt`。
- 哪个更快取决于显卡和 cuDNN 的版本，没有现成的数字，要在自己的机器上各跑几十步比 `train.log` 里的 `iter time`。

## 预设

预设是数据目录的 `presets/` 下的 YAML 文件，分 `preprocess`、`train` 和 `visual` 三节，只需写要改的键，没写的用内置默认。`train` 里除了 `attention_backend`、`sample_*` 和 `auto_upload`，键名和所在的表（`model`、`adapter`、`optimizer`）都和 diffusion-pipe 的配置文件一样，含义也一样；`dataset` 对应它的数据集配置文件，其中 `num_repeats` 和 `cache_shuffle_num` 多一个取值 `auto`。命令行参数优先于预设。用 `-c 预设名` 选择，例如 `presets/style.yaml` 对应 `-c style`；不加 `-c` 时用 `presets/default.yaml`。

下面列出全部键及其内置默认值：

```yaml
preprocess:
  trigger: ""
  # 下面四项决定选图，在 --review 时生效并记进数据集；--review 过的数据集，-p / -t 沿用当时的值
  # 前两项在 --review 的页面上可以改，这里写的只是第一次 --review 时的初始值；tag 可以带 * 通配
  include_images: []     # 只有同时带这些 tag 的图片参与训练，如 [solo]
  exclude_images: []     # 带其中任何一个 tag 的图片不参与训练，如 [ai-generated, lowres, sketch]
  min_size: 0            # 等效正方形边长下限（width × height >= min_size²），0 是不限制
  dedup: true             # 去重（自动去除像素相同的图片）
  add_missing_tags: true  # caption 里加上 --review 时模型补的 tag
  remove_tags: []         # 从 caption 中去掉的 tag
  prefix_tags: []         # 加在 caption 前面的 tag（在触发词之后）
  meta_tags: [highres, absurdres, incredibly_absurdres, lowres, official_art, anime_screenshot,
              game_cg, scan, traditional_media, novel_illustration, jpeg_artifacts]
                          # 写进 caption 的 meta 类 tag，其余 meta 类 tag 不写
  include_rating: true    # caption 中加入 safe / sensitive / nsfw / explicit
  include_year: true      # 加入 "year 2025"
  include_artist: true    # 加入 "@画师名"

train:
  max_steps: 2000         # 训练的总步数，一步是一个有效 batch 的一次权重更新
  micro_batch_size_per_gpu: 4   # 单卡微批大小（有效 batch = micro_batch_size_per_gpu × gradient_accumulation_steps）
  gradient_accumulation_steps: 1 # 梯度累积步数
  lr_scheduler: constant  # 学习率调度：constant、cosine 或 linear
  ema_decay: 0            # LoRA 权重的 CPU fp32 指数滑动平均衰减率（如 0.99），0 是关闭
  huber_delta: 0          # 大于 0 时改用 Huber loss 抑制离群梯度尖峰，0 是标准 MSE
  save_every_n_steps: 200 # 每隔多少步保存 LoRA，llk 同时保存训练状态（用于 --resume）；结束时总会保存
  activation_checkpointing: true   # 激活检查点，省显存
  uncond_fraction: 0      # 以空 caption 训练的比例
  compile: false          # 用 torch.compile 编译模型：第一步要多等半分钟左右，之后每步更快；结果和不编译不是逐位相同
  dataset:
    resolutions: [1024]   # 训练分辨率，可以写 1～3 个（如 [768, 1024]），每个 epoch 按每个分辨率把所有图各过一遍
    num_repeats: auto     # 每个 epoch 每张图用几次；auto 取让每个桶都凑满 batch 的值（见「分桶和重复」）
    cache_shuffle_num: 0  # 缓存文本编码时每张图生成几种保前缀打乱的 caption，0 是不打乱，auto 等于 batch 大小
    shuffle_tags: false   # 在线文本编码（cache_text_embeddings: false）时每一步保前缀随机打乱普通 tag
    tag_dropout: 0        # 在线文本编码时每一步随机丢弃普通 tag 的概率（如 0.1），固定前缀不丢
    max_buckets: 9        # 自动分桶允许拆出的最大桶数（1～16）
    min_bucket_size: 0    # 每桶最少图片张数，不足的自动并入相邻桶（0 为自动按正则代价决定）
    ar_buckets: []        # 手动指定分桶宽高比列表（非空时跳过自动搜索；也可在 --review 页面交互合并）
  adapter:
    rank: 32
    dtype: bfloat16       # 训练时 LoRA 权重的精度：bfloat16 或 float32。优化器的状态跟着它；float32 多占一点显存。
                          # 保存出来的 LoRA 总是 bf16，前向计算也总是 bf16
    exclude_modules: []   # 按子串或正则排除不挂 LoRA 的线性层，如 [adaln_modulation]
  optimizer:
    type: adamw_optimi    # 也可用 StableAdamW、AdamW8bitKahan，或者自己估计学习率的 Prodigy（要配 adapter.dtype: float32，见「自动估计学习率」）
    weight_decay: 0.01    # 权重衰减
    d_coef: 1             # 只有 Prodigy 用：它估计出来的步长乘上这个数
    # 下面三项是手动设学习率时才要管的，type 是 Prodigy 时可以不动
    lr: 2.0e-5            # 学习率，Prodigy 不用它。Anima 作者的建议：rank 32 的 LoRA 从 2e-5 起步，再按效果增减
  warmup_steps: 0         # 开头这么多步里学习率从接近 0 线性升上去（diffusion-pipe 的示例配置是 100）；用 Prodigy 时可以是 0
  model:
    llm_adapter_lr: 0     # LLM adapter 的学习率，0 是不训练它（作者的建议；数据很多、全新概念很多时才值得试）；用 Prodigy 时必须是 0
    shift: 3              # 时间步偏移（3 对齐 Anima 推理调度），大于 1 时多训练噪声大的时间步，1 是不偏移
    flux_shift: false     # 按当前 batch 的潜空间分辨率自动计算时间步偏移，开启时忽略上面的 shift
    cache_text_embeddings: true # 预先缓存文本编码；设为 false 改为每步在线编码（配合 shuffle_tags / tag_dropout）
  attention_backend: flash   # 注意力后端：flash、cudnn 或 fa4（见「注意力后端」）
  sample_count: 0         # 每次保存 LoRA 后用它出几张预览图，0 是不出图（见「训练中出预览图」）
  sample_prompts: []      # 预览图的正向提示词（列表），轮流使用；不写就从训练集的 caption 里固定挑几条
  sample_positive: "masterpiece, best quality, score_7"
                          # 加在每条正向提示词前面的共用部分，放质量词；留空就是不加
  sample_negative: "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration"
                          # 预览图的负向提示词，所有图共用；留空就是不用
  sample_seeds: []        # 每张预览图的种子，如 [1, 2, 3, 4]，个数和 sample_count 一样；不写就是 1, 2, 3, ...
  sample_steps: 30        # 预览图的采样步数
  sample_cfg: 4.5         # 预览图的 CFG
  sample_preload: true    # 训练一开始就加载好出图用的模型并一直留着；关掉就是每次出图临时加载、出完释放
  sample_pause: true      # 出图时暂停训练，图出完再继续；关掉就是出图和训练同时进行
  auto_upload: false      # 每次保存后在后台把训练输出上传到 HF_REPO（见「训练时自动上传」）

visual:                   # 训练统计画成什么图（见「训练统计和曲线」）
  charts: [loss, grad_norm, prodigy_d]  # 每次保存时画哪些指标，还可以写 timestep、epoch、skipped
  average_fraction: 0.1   # 进度条和图上的平均取最近多少步：已记录步数的这么一部分
  average_min_steps: 10   # 这个平均最少取多少步；上一项写 0 时就是固定取这么多步
```

仓库自带的 [presets/default.yaml](presets/default.yaml) 是作者自己在用的一份，和上面的内置默认差得不少：

- 优化器是 Prodigy（`d_coef: 2`），`adapter.dtype: float32`，排除 `adaln_modulation`，`warmup_steps: 100`，配合 `lr_scheduler: cosine` 与 `ema_decay: 0.99`。
- 10000 步，`micro_batch_size_per_gpu: 8`，每 500 步保存一次，`compile: true`，`uncond_fraction: 0.1`，`model.shift: 3`，`attention_backend: cudnn`。
- 在线编码文本（`cache_text_embeddings: false`），开启每步保前缀 `shuffle_tags: true` 与 `tag_dropout: 0.1`。
- 每次保存出 5 张预览图，提示词写的是具体的角色，要换成自己的。
- 排除 AI 图、低质量图和小于 `min_size: 512` 的小图，caption 不含评级 / 年份 / 画师。

不加 `-c` 时用的是它，而不是内置默认，可以按自己的需要修改。

## 在机器之间搬数据

### 打包数据集：`--pack` / `--unpack`

```bash
llk --pack hatsune_miku                         # 生成 datasets/hatsune_miku.tar.zst
llk --unpack hatsune_miku                       # 解压 datasets/hatsune_miku.tar.zst 到 datasets/hatsune_miku/
llk --unpack /path/to/hatsune_miku.tar.zst      # 也可以直接给压缩包路径
```

把整个数据集目录（图片、caption、`metadata.jsonl`、`review.json` 等，跳过下载到一半的 `.part` 文件）打成一个 tar + zstd 压缩包，放在 `datasets/` 下。图片本身是 WebP，基本压不小，打包主要是方便拷贝和上传；压缩包带校验和，传输损坏会在解压时报错。

`--review` 的结果和缓存（`review.json`、查重的哈希和画面特征、补标的预测）都在数据集目录里，跟着压缩包走。这些缓存靠文件大小和修改时间认图片，压缩包里记了精确到纳秒的修改时间，解压后原样恢复，所以在另一台机器上训练不用重新查重和补标，也不需要再下载那两个模型。训练视图和 latent 缓存（`derived/` 下）不在压缩包里，换机器后第一次训练会重新编码一次。

解压时数据集名取自压缩包内容。目标已存在时会先询问，确认后整个替换（`-y` 跳过询问）；解压失败不会动原有的数据集。

`llk --upload` 会自动打包上传，`llk --fetch` 会自动下载解压，经 Hugging Face 中转时不需要手动打包。

### 经 Hugging Face 中转：`--upload` / `--fetch`

在机器之间搬训练输出和数据集，比如在计算中心训练完把结果取回本地。中转用自己的 Hugging Face 私有仓库：

```bash
llk --upload                         # output/ 下的全部训练输出 → 仓库的 output/
llk --upload kincora_20261126-1645   # 一个训练输出 output/<名字>/ → 仓库的 output/<名字>/
llk --upload kincora                 # 数据集：打包后上传到仓库的 datasets/kincora.tar.zst
llk --upload run_a run_b             # 名字可以写多个，依次上传

llk --fetch kincora_20261126-1645    # 仓库的 output/<名字>/ → 本地 output/<名字>/
llk --fetch kincora                  # 仓库的 datasets/kincora.tar.zst → datasets/，并自动解压
```

- 使用 `config` 里的 `HF_API_KEY`，不需要浏览器登录，token 不会过期。上传需要 write 权限，只取回的机器用 read 权限即可（在 <https://huggingface.co/settings/tokens> 生成 Write 类型，或 Fine-grained 类型勾选自己仓库的写权限）。
- 仓库默认是 `<用户名>/loralake`，私有的 dataset 仓库，不存在时自动创建；可用 `HF_REPO` 指定。
- 上传时名字先按本地 `output/` 下的训练输出查找，找不到再按数据集查找；取回时按仓库里的训练输出和数据集查找，找不到会列出仓库里有哪些。覆盖本地已有的内容前会确认，`-y` 跳过。
- 训练输出整个目录上传；训练中断时目录里还有训练状态，可以拿到别的机器上续训。仓库里的 `output/<名字>/` 会和本地保持一致：本地已经删掉的文件（被新状态替换的旧训练状态、训练完成后删掉的训练状态）在仓库里也会删掉。不写名字时逐个上传 `output/` 下的训练输出，开始前列出各自的大小并确认一次；没有变化的文件不会重复上传，可以随时重新运行。
- 训练时自动上传见上文的 [`auto_upload`](#训练时自动上传auto_upload)。
- 中断后重新运行同一命令即可：上传时没有变化的大文件不会重复传，取回时从断点继续（临时目录 `output/.hf-fetch`、`datasets/.hf-fetch`）。会使用 `config` 里的 `PROXY`。很多计算中心只有登录节点能上网，这时在登录节点上运行。
- 取回的训练输出替换本地同名目录，中断的训练取回后可以直接 `llk --resume <名字>`。

### 迁移到另一台机器

在新机器上 `git clone` + `./install.sh`（或 Docker）之后，按[数据目录](#数据目录)里的内容逐项处理：

- `config`：复制旧机器的，按新机器改 `COMFY_MODELS_PATH` 等路径；或者重新从 `config.example` 填写
- `datasets/`：需要继续用的数据集复制 `datasets/<tag>/`（用 `cp -a`、`rsync -a` 这类保留修改时间的方式，否则查重和补标的缓存会失效），或者在旧机器上 `llk --upload`、新机器上 `llk --fetch`；下载中断的数据集复制过去后重新运行 `llk -d` 可以续传
- `presets/`：自己改过的 `presets/*.yaml` 记得提交或一并复制
- `output/`：要保留或要续训的训练输出，复制或经 `--upload` / `--fetch` 中转
- `derived/` 和 `.cache/` 不用复制：前者训练时会重新生成，后者会自动重新下载
- 模型文件放到新机器的 ComfyUI `models/` 下，或者用 `ANIMA_*` 指定；也可以运行 `./install_models.sh` 从 Hugging Face 下载

## 代码结构

```
loralake/
├── cli.py         命令行：选项定义，分发到 commands/，统一处理错误和退出码
├── commands/      每个操作一个模块：打印、确认、把下面各层拼起来（download、preprocess、review、train、archive、hub）
├── manifest.py    run.json 的读写（续训靠它沿用开始训练时的设置）
├── presets.py     预设的读取和类型检查，命令行选项对预设的覆盖
├── core/          公共部分：config、错误类型和退出码、终端输出、数据集记录、分桶（buckets）、HTTP 请求、文件工具、后台队列
├── download/      -s / -d：Danbooru API（booru/）、HF 镜像（mirror）、下载器（downloader）
├── preprocess/    --review / -p：整理结果（curation）、去重（dedup，用到哈希 fingerprint 和画面特征 lookalike）、
│                  补标（missing_tags，用到打标模型的预测 tagger 和网络结构 tagger_model）、
│                  选图（selection）、caption（anima）、训练视图（views）、整理页面的服务（review）和
│                  页面本身（review_page/：每个步骤一个脚本，放在 steps/ 下）
├── train/         -t / -r：训练过程（session）、训练输出目录里的路径（layout）、
│                  diffusion-pipe 的进程和文件（diffpipe）、它的输出格式（logparse）、进度显示（progress）、
│                  从日志里取出每一步的指标（metrics）、
│                  训练进程里的 NaN 检查（guard）、预览图（preview、sample）、
│                  模型查找（models）、配置生成（settings）、旧版设置的换算（legacy）
├── transfer/      打包和解压（archive）、Hugging Face 仓库（hub）、训练中自动上传（auto_upload）
└── visual/        统计和画图，不依赖训练：一步一行的指标表和滑动平均（stats）、
                   图表（charts，一种图一个类）、预设的 visual 一节（settings）；
                   哪个指标用哪种画法由 train/metrics 定
tests/             单元测试，几秒钟跑完，不需要显卡和网络
```

依赖只有一个方向：`core` ← `visual` ← `download` / `preprocess` / `train` / `transfer` ← `presets` ← `manifest` ← `commands` ← `cli`，中间四个包互不依赖（`tests/test_layering.py` 会检查）。这四个包只做事和抛出错误（都继承 `core.errors.LoralakeError`），不决定退出码；提示、确认和退出码都在 `commands/` 和 `cli.py`。

diffusion-pipe 作为子模块放在 `third_party/`，用的是 [Zhou-London/diffusion-pipe](https://github.com/Zhou-London/diffusion-pipe) 的定制分支：在[上游](https://github.com/tdrussell/diffusion-pipe)之上加入了降低单步开销、跨轮批次重排、在线保前缀洗牌与 Tag Dropout、空提示词掩码对齐、偏上 LANCZOS 裁切和 LoRA EMA 等改动。`train/guard.py` 在训练进程启动时负责选定注意力后端并挂上梯度监控与预览暂停，`train/logparse.py` 里的正则是 llk 依赖的全部 diffusion-pipe 输出格式，升级子模块后训练进度显示不对时先看这里。

改代码之后的检查（`pip install -e ".[dev]"` 装上 mypy 和 pytest）：

```bash
mypy
```

```bash
pytest
```

## 更新日志

### 2026-12-07

- **批次重排与分桶修正**：每个 epoch 和每轮 `num_repeats` 重新打乱样本与桶顺序并避免单批内重样（支持持久化种子续训）；`plan_buckets` 按 `16px` 取整后的实际像素尺寸合并候选桶、抑制单批微桶碎片化，开放 `max_buckets` / `min_bucket_size` / `ar_buckets`，并在 `--review` 页面支持实时调节桶数与单桶一键「并入邻桶」。
- **文本条件与空提示词对齐**：修复 `uncond_fraction` 空提示词产生全零掩码的问题，与 ComfyUI 推理对齐；新增在线文本编码（`model.cache_text_embeddings: false`），支持固定触发词与结构化前缀在前的每步随机洗牌（`shuffle_tags`）和普通标签随机丢弃（`tag_dropout`）。
- **DiT 训练优化**：`model.shift` 默认对齐至 `3.0` 并支持分辨率自适应偏移（`model.flux_shift`）；支持按子串/正则排除模块（`adapter.exclude_modules`，如排除 `adaln_modulation`）；开放 `gradient_accumulation_steps`、`lr_scheduler`（`cosine` / `linear` 按 `max_steps` 比例退火）、`huber_delta` 与零显存 CPU 端 `ema_decay`。
- **图像预处理与并发安全**：全链路补齐 EXIF 方向转正，训练侧改用 `LANCZOS` 插值与竖图偏上取景（`centering=(0.5, 0.25)`），新增最小物理尺寸过滤 `preprocess.min_size`（`--min-size`）；修复共享训练视图并发加锁顺序与跨盘复制修改时间校验。

### 2026-12-05

- 支持多分辨率训练、逐步统计落盘（`stats.csv`）与指标曲线绘制。
- 支持 Prodigy 自适应学习率优化器、`float32` LoRA 权重训练、梯度范数监控及每步时间步与样本名日志。

### 2026-12-04

- `--review` 页面支持选图条件筛选、模型补标审核、分桶与重复次数预览。
- `guard.py` 支持检测 NaN/inf 梯度并无损跳过当步权重更新，支持 `flash` / `cudnn` / `fa4` 注意力后端预检与切换。

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1e3a8a,50:0e7490,100:0891b2&height=90&section=footer" width="100%" alt="" />
</div>
