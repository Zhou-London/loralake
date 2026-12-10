<div align="center">

<img src="https://capsule-render.vercel.app/api?type=soft&color=0:1e3a8a,50:0e7490,100:0891b2&height=190&section=header&text=loralake&fontSize=76&fontColor=ffffff&fontAlignY=42&desc=From%20Danbooru%20tags%20to%20an%20Anima%20LoRA&descSize=20&descAlignY=70" width="100%" alt="loralake" />

<p><a href="README.md">简体中文</a> · <b>English</b></p>

<p>
<a href="#install"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" /></a>
<a href="#install"><img src="https://img.shields.io/badge/PyTorch-2.14.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.14.0" /></a>
<a href="#install"><img src="https://img.shields.io/badge/CUDA-13.0-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA 13.0" /></a>
<a href="#install"><img src="https://img.shields.io/badge/Ubuntu-22.04%20%7C%2024.04%20%7C%20WSL2-E95420?style=flat-square&logo=ubuntu&logoColor=white" alt="Ubuntu 22.04 | 24.04 | WSL2" /></a>
<br />
<a href="#docker"><img src="https://img.shields.io/badge/Docker-supported-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker" /></a>
<a href="#google-colab"><img src="https://img.shields.io/badge/Colab-notebook-F9AB00?style=flat-square&logo=googlecolab&logoColor=white" alt="Google Colab" /></a>
<a href="https://huggingface.co/circlestone-labs/Anima"><img src="https://img.shields.io/badge/Model-Anima-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Model: Anima" /></a>
<a href="https://github.com/tdrussell/diffusion-pipe"><img src="https://img.shields.io/badge/Trainer-diffusion--pipe-6E56CF?style=flat-square" alt="Trainer: diffusion-pipe" /></a>
<a href="#code-layout"><img src="https://img.shields.io/badge/mypy-strict-2A6DB2?style=flat-square" alt="mypy strict" /></a>
<a href="#code-layout"><img src="https://img.shields.io/badge/tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" /></a>
</p>

</div>

A command line tool that downloads images from Danbooru, prepares captions and trains Anima LoRAs with [diffusion-pipe](https://github.com/tdrussell/diffusion-pipe). It runs on Ubuntu (native or WSL2) with an NVIDIA GPU.

| Stage | What it does |
|---|---|
| **Download** | Fetches images by tag from a Hugging Face mirror and the Danbooru CDN; an interrupted download continues |
| **Curate** | In the browser: set the image conditions, remove duplicates, check the tags a model added, look at the buckets |
| **Train** | Trains by step count, interrupt and resume at any time; NaN gradients are skipped; Prodigy estimates the learning rate |
| **Observe** | Every step's statistics go to `stats.csv` and are drawn as charts; after each save the LoRA just saved renders preview images |
| **Move** | Packs datasets; training output and datasets go through a private Hugging Face repository, with upload while training |

> The messages `llk` prints and the review page are in Chinese only. Where this document refers to a label on the page, it gives the Chinese label followed by a translation.

A typical run:

```bash
llk -s 初音未来                  # search a tag, see the post count and estimated size
llk -d hatsune_miku              # download to datasets/hatsune_miku
llk --review hatsune_miku        # curate in the browser: image conditions, duplicates, discards, tags, buckets
llk -p hatsune_miku              # preview the captions
llk -t hatsune_miku              # train, results in output/
```

`llk --help` lists every option. This document goes in this order: [Install](#install) → [Configuration](#configuration) → the commands of the run above → [Presets](#presets) → [Moving data between machines](#moving-data-between-machines) → [Code layout](#code-layout) → [Changelog](#changelog).

## Install

Pick one of three ways: directly on the machine (below), [Docker](#docker), or [Google Colab](#google-colab).

Requirements:

- Ubuntu 22.04 / 24.04 (native or WSL2), with `git` and `curl` (`sudo apt install -y git curl`)
- NVIDIA driver 580 or newer (required by CUDA 13.0). On native Ubuntu install it with `sudo ubuntu-drivers install`; on WSL2 install the driver on Windows only, not inside WSL
- Three model files: the Anima base model, the Qwen3 0.6B text encoder and the Qwen-Image VAE (usually already under ComfyUI's `models/`; otherwise download them with [`./install_models.sh`](#download-the-models-install_modelssh))

```bash
git clone --recurse-submodules https://github.com/Zhou-London/loralake.git ~/loralake
cd ~/loralake
./install.sh
```

On WSL keep the repository on the Linux file system (such as `~/loralake`), not under `/mnt/c`, otherwise reading and writing caches and training data is very slow.

`install.sh` does the following in order: initialises the diffusion-pipe submodule → installs [Miniforge](https://github.com/conda-forge/miniforge) to `~/miniforge3` if there is no conda → creates the `loralake` environment (Python 3.12, `cuda-nvcc` 13.0, PyTorch 2.14.0+cu130; also neovim from conda-forge if the system has no `nvim`) → installs the dependencies of diffusion-pipe and `llk` → creates `config` from `config.example` → checks that the GPU is usable. The script can be run again; after updating the code, run it once more to bring the dependencies in line.

- Dependency versions are pinned by [env/constraints.txt](env/constraints.txt) by default (a combination verified to train). To use the latest versions of diffusion-pipe's dependencies: `./install.sh --latest`.
- The environment name can be changed with `LORALAKE_ENV=xxx ./install.sh`.
- Without conda, when a Python with a CUDA build of PyTorch is already there: `./install.sh --system` installs into the current Python, keeps the existing torch and does not use `env/constraints.txt`. `nvcc` must be on the path (deepspeed needs it at import).

After that, activate the environment in every new terminal:

```bash
conda activate loralake
llk --help
```

### Docker

A machine with Docker does not need `install.sh`; it can use the packaged image (Ubuntu 24.04 + Python 3.12 + PyTorch 2.14.0+cu130 and FlashAttention-4, dependency versions as in [env/constraints.txt](env/constraints.txt)). Requirements: NVIDIA driver 580 or newer, Docker, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

Build and export the image package (run `git submodule update --init --recursive` before building):

```bash
docker build -t loralake .
docker save loralake:latest | zstd -T0 -19 -o loralake.tar.zst
```

On the target machine put `loralake.tar.zst` and [compose.yaml](compose.yaml) into the data directory (the repository root is one), then:

```bash
docker load -i loralake.tar.zst
docker compose up -d                  # start the container
docker compose exec loralake bash     # enter it and run llk -t miku and so on inside
```

- The directory holding `compose.yaml` is the [data directory](#data-directory), mounted at `/data` in the container: `config`, `datasets/`, `derived/`, `output/` and your own `presets/` all live there. The presets built into the image (`default` and so on) remain available; a preset of the same name in the data directory takes precedence.
- Machine settings go into `.env` in the same directory:
  - `LORALAKE_USER=1000:1000`: run as a normal user (root by default), so that the files created belong to you.
  - `COMFY_MODELS_PATH=/path/to/ComfyUI/models`: the model directory, mounted read-only at `/models`. Without it, `models/` under the data directory is used; run `bash /opt/loralake/install_models.sh` in the container to download the models there.
- The container uses the host network and the host's shared memory. A proxy at `127.0.0.1` in `config` works as usual, and the `--review` page opens at `http://localhost:8765/` as usual.
- Stop and remove the container: `docker compose down`. The data is in the mounted directory and is not affected.
- Colab cannot run Docker; use the Colab way below.

### Google Colab

Use [colab.ipynb](colab.ipynb): upload it to Colab (or open it from GitHub in Colab), fill in the settings and run the cells in order (or "Run all").

- Choose an L4 or better GPU (A100 / H100) as the runtime type. The T4 (free tier) does not support bf16 and is not suitable for training.
- `install.sh` detects Colab and uses `--system` mode, keeping Colab's own PyTorch (to use `fa4` on an H100, set `INSTALL_FA4` to `True` in the cell). At the time of writing (2026-11) Colab has Ubuntu 24.04, Python 3.13, torch 2.14.1+cu130 and driver 580.82.07.
- Google Drive is not mounted; everything runs on local disk under `/content/loralake`: `config` and the preset are each in their own cell (`HF_API_KEY`, when left empty, falls back to `HF_TOKEN` in the environment or Colab Secrets) and are written and checked when run; the models are pulled from Hugging Face with [`install_models.sh`](#download-the-models-install_modelssh); datasets are pulled from your private Hugging Face repository with [`llk --fetch`](#through-hugging-face---upload----fetch) (optional cells also cover Danbooru download and `--review`).
- The preset turns [`auto_upload`](#upload-during-training-auto_upload) on by default, syncing outputs and training states to `HF_REPO` at every save so an interrupted run can be fetched and resumed with `llk --resume` in a new session.
- Once `llk --upload` succeeds in the final cell, it releases the Colab runtime (`runtime.unassign()`) automatically so an idle session does not spend compute units; set `SHUTDOWN = False` to keep the session open.

### Download the models: `install_models.sh`

When there are no ComfyUI models at hand (a new server, for example), this downloads the three models (about 5.6GB in total) from [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) on Hugging Face and sets `ANIMA_DIT` / `ANIMA_QWEN3` / `ANIMA_VAE` in `config` to the downloaded paths:

```bash
./install_models.sh                  # download to models/ under the data directory
./install_models.sh --dir ~/ComfyUI/models   # or to a given directory (laid out in ComfyUI's subdirectories as well)
```

It needs neither the conda environment nor an HF token, and it uses `PROXY` from `config`. Files already downloaded are skipped, and an interrupted download continues when run again. The models are under the CircleStone Labs non-commercial licence.

## Configuration

### Data directory

The machine's configuration and all data live under the data directory, none of it in git. By default the data directory is the repository root; with Docker it is the directory holding `compose.yaml` (`/data` in the container, set by the environment variable `LORALAKE_HOME`).

```
<data directory>/
├── config               configuration of this machine
├── presets/             presets (the repository ships default.yaml)
├── datasets/<dataset>/  downloaded images, tags, metadata.jsonl, and the result of --review
├── derived/<dataset>/   what can be regenerated at any time: training view and latent cache (anima/), thumbnails of the review page
├── output/<name>/       training output
├── models/              models downloaded by install_models.sh (absent when ComfyUI's models are used)
└── .cache/              HF mirror index, duplicate detection model, tagging model
```

### config

Edit `config` in the data directory (`KEY=VALUE`, lines starting with `#` are comments; see [config.example](config.example) for a template). At least `COMFY_MODELS_PATH` or the three `ANIMA_*` are needed (`./install_models.sh` fills in `ANIMA_*`), and `HF_API_KEY` is recommended for downloading large datasets.

| Key | Meaning | Default |
|---|---|---|
| `DANBOORU_LOGIN` / `DANBOORU_API_KEY` | Danbooru user name and API key; both are needed | anonymous |
| `HF_API_KEY` | Hugging Face token, used for downloads from the HF mirror (accept the terms on the dataset page first), `llk --upload` (needs write permission) and `llk --fetch` | the environment variable `HF_TOKEN` |
| `HF_REPO` | The private repository used by `llk --upload` / `--fetch` (the old name `HF_UPLOAD_REPO` still works) | `<user name>/loralake` |
| `PROXY` | HTTP proxy address | none |
| `DOWNLOAD_WORKERS` | Concurrent downloads from the Danbooru CDN | 8 |
| `MIRROR_WORKERS` | Concurrent downloads from the HF mirror | 32 |
| `DATASET_DIR` / `DERIVED_DIR` / `OUTPUT_DIR` | Directories of datasets, training views and training output (relative paths are relative to the data directory) | `datasets` / `derived` / `output` |
| `COMFY_MODELS_PATH` | ComfyUI's `models` directory. On native Linux something like `~/ComfyUI/models` (write an absolute path); from WSL to a ComfyUI on Windows something like `/mnt/c/Users/<user name>/Documents/ComfyUI/models` | none |
| `ANIMA_DIT` / `ANIMA_QWEN3` / `ANIMA_VAE` | The base model, text encoder and VAE files given directly; when empty they are looked up in the models directory | automatic |

## Search tags: `-s` / `--search`

```bash
llk -s 初音未来
llk -s miku --limit 20
```

Aliases in English, Japanese, Chinese and other languages work. It lists the matching tags with their category, post count, number of downloadable images and estimated size. `--limit` sets how many are shown (10 by default).

## Download: `-d` / `--download`

```bash
llk -d hatsune_miku
llk -d hatsune_miku kimono            # more tags follow directly, the same as searching "hatsune_miku kimono"
llk -d hatsune_miku --limit 500 -y
```

| Option | Meaning |
|---|---|
| `--include TAGS` | Download only posts that have all of these tags, comma separated |
| `--exclude TAGS` | Skip posts that have any of these tags, comma separated (with or without the `-` prefix) |
| `--limit N` | Download at most N images this time |
| `--output DIR` | Where to save, `datasets/<tag>` by default |
| `--workers N` | Overrides `DOWNLOAD_WORKERS` |
| `--mirror` / `--no-mirror` | Force the HF mirror on / off |
| `-y` / `--yes` | Skip the confirmation |

### Sources

1. **HF mirror**: [nyanko-devs/danbooru2026](https://huggingface.co/datasets/nyanko-devs/danbooru2026), with the offset index of [petersunde/danbooru2026-index](https://huggingface.co/datasets/petersunde/danbooru2026-index) to fetch images by post id; it covers ids up to 11,786,128. Mirror images are WebP (quality 95), and images over 4MP are scaled down to 4MP.
   - `HF_API_KEY` is required. The first use downloads an index of about 80MB, cached in `.cache/`.
   - By default it is used only when 200 or more images are planned; `--mirror` forces it on.
2. **Danbooru CDN**: images the mirror does not have (newer posts, images missing from the mirror) come from the CDN.
   - With fewer than 150 images to fetch from the CDN, they are downloaded at full speed; with 150 or more, requests are limited to 2.5 per second to avoid running into the rate limit all the time.
   - When rate limited, it pauses for 60 seconds and goes on.

All images end up as WebP: originals from the CDN are checked against their md5 and transcoded (quality 95, alpha channel kept).

### How include / exclude are applied

Danbooru limits the number of tags in one search (2 for a Member account; `id:` and `rating:` do not count). llk first uses up what the server allows: the rarest include tags first, then the exclude tags that cover the most posts. The rest is filtered locally by each post's own tags, without extra requests, and images filtered out are not downloaded. Before starting it shows the actual server-side search and the local filters.

Filtering at download is for coarse selection (only solo, no comic, for example); fine-grained exclusion such as image quality or AI images belongs to `exclude_images` at `--review`.

### What is saved

```
datasets/<tag>/
├── danbooru_<id>.webp     image
├── danbooru_<id>.txt      original tag list
├── metadata.jsonl         metadata of every image (tags, rating, size, parent post, source mirror/cdn and so on)
├── review.json            the result of llk --review (only after curating, see below)
├── .dedup_cache.json      hash cache of duplicate detection (only after detection, can be deleted)
├── .dedup_embeddings.npz  image feature cache of duplicate detection (only after --review, can be deleted)
└── .tagger_cache.json     prediction cache of added tags (only after --review, can be deleted)
```

After an interruption or failures, run the same command again to continue; what is already downloaded is skipped. With failed items the exit code is 2.

## Curate a dataset: `--review`

```bash
llk --review hatsune_miku
llk --review hatsune_miku -c style --include-images solo --exclude-images lowres,sketch
```

This starts a page on the machine (<http://localhost:8765/> by default; the next free port is taken when it is in use, or set one with `--port`); on WSL open it in the browser on Windows. Changes are saved to `datasets/<tag>/review.json` as they are made; press Ctrl+C in the terminal when done.

**The images left on the page are the images `-t` trains on.** The options that decide which images are used take effect at this step and are recorded in `review.json` together with the result; `-p` and `-t` afterwards reuse them and no longer look at these options in the preset or on the command line (a notice is shown when they differ). For a dataset never opened with `--review`, `-p` and `-t` still select images by the preset.

The two image conditions (include only / exclude) can be edited on the page. `include_images` and `exclude_images` in the preset are only the initial values of the first `--review`; a later `--review` starts from the conditions left on the page, and the preset's no longer apply (a notice is shown when they differ). `--include-images` / `--exclude-images` on the command line replace that condition on the page. The switches for duplicate removal and added tags follow the preset and the command line at every `--review`.

| Option | Meaning | Preset key | Built-in default |
|---|---|---|---|
| `-c` / `--config PRESET` | Use a preset under `presets/` or a given YAML file | | `presets/default.yaml` |
| `--include-images TAGS` | Only images that have all of these tags are trained on, comma separated, `*` wildcards allowed | `preprocess.include_images` | none |
| `--exclude-images TAGS` | Images that have any of these tags are not trained on, comma separated, `*` wildcards allowed | `preprocess.exclude_images` | none |
| `--dedup` / `--no-dedup` | Turn duplicate removal on / off | `preprocess.dedup` | on |
| | Whether tags added by the model are used (see "Adding missing tags" below) | `preprocess.add_missing_tags` | on |
| `--micro-batch-size-per-gpu N` | Batch size, only used to plan the buckets, not recorded in `review.json` | `train.micro_batch_size_per_gpu` | 4 |
| | How many times each image is used per epoch and which resolutions there are, also only used to plan the buckets (see "[Buckets and repeats](#buckets-and-repeats)" below) | `train.dataset.num_repeats`, `train.dataset.cache_shuffle_num`, `train.dataset.resolutions` | `auto`, 0, 1024 |

At the top of the page are four steps in the order they are handled; click one to switch. The red number after a step name is how much is left to handle (duplicate groups to confirm, leftovers that do not fill a batch), and the number after 「图片」 (Images) is how many images are kept now; steps turned off in the preset are grey. The first time, the page opens at the step with a red number; later it remembers the step last viewed. Shortcut keys are shown on their buttons.

1. **去重 (Duplicates)**: compare the images of each suspected duplicate group, discard the unwanted ones and click 「确认」 (Confirm) (or press Enter; the up and down arrow keys jump between groups). Above each group is the reason they were grouped (parent and child posts / nearly identical image / similar image), the image with the highest resolution is in bold, and below are tags that help to decide, such as `textless version` and `watermark`. The filter can switch to 「全部」 (All) to look back at confirmed groups, or to 「自动去除」 (Removed automatically) to see which images were removed as the same image and which one was kept.
2. **补标 (Added tags)**: check the tags the model added (see "Adding missing tags" below). The left side lists the added tags by how often they occur; click one and the right side shows the images that got this tag, those the model was least sure about first, with the confidence as a percentage in the lower left corner of the thumbnail. Mark wrong ones as 「不要」 (Unwanted) with X (or the button in the upper right corner of the thumbnail), and press again to restore; when a whole tag is unwanted click 「这些都不要」 (None of these). With no tag chosen it shows all images that got tags and how many each got. This step only shows images that are not discarded.
3. **图片 (Images)**: the images are in two parts that do not overlap. The filter on the left (selectable / kept / discarded / tags edited) looks at the images selectable at this step, each of which is either kept or discarded. 「已排除」 (Excluded) at the far right of the toolbar shows separately the images that earlier steps already decided not to use: those that do not meet the image conditions and those discarded in the Duplicates step, with the reason in the lower left corner of the thumbnail. The left side lists the tags on all images by how often they occur (those of the post and those added by the model together); click one to see only images with this tag, click again or click 「全部 tag」 (All tags) to cancel; the input at the top of the list filters the list by name. Above the images are the image conditions (see "Image conditions" below); excluded images are not trained on and do not appear in the Added tags and Buckets steps.
4. **分桶 (Buckets)**: lists the remaining images by the buckets used in training (see "[Buckets and repeats](#buckets-and-repeats)" below). Each bucket has its shape drawn in front, with its aspect ratio and image count, and on the right the width and height in training (one per resolution). When `num_repeats` in the preset is `auto` (the default) no image is dropped, and this step only shows what is in each bucket. When `num_repeats` is a fixed number and a batch cannot be filled, the batch that is not full is drawn after the bucket name: one cell is one position, solid cells are cut off, hollow cells are missing. You can then decide which images to remove or add: discard a few in the bucket with leftovers, or switch the filter to 「连同丢弃的」 (Including discarded) and restore a few. After every change the buckets are planned again from the remaining images, so the division into buckets may change.

#### Image conditions

Above the Images step are two groups of tags. Changes take effect and are saved at once, and Buckets and the other steps are recomputed:

- **只包含 (Include only)**: an image must have every tag here to be trained on.
- **排除 (Exclude)**: an image with any tag here is not trained on.

The number after each tag is how many images have it; click the tag name to see those images, click × to remove the condition.

There are two ways to add a condition:

- **The tag list on the left**: hover over a row and a green "+" and a red "−" appear on the right; "+" adds the tag to Include only, "−" adds it to Exclude. Tags already in a condition are green or red in the list; click that button again to take them out.
- **The search box**: type `solo -chibi` and what you see is what would remain with the conditions applied; click 「设为条件」 (Set as conditions) in the search box, and `solo` goes to Include only, `chibi` to Exclude. Conditions with `*` wildcards are added here, for example `*_(azur_lane)` matches any tag ending with it, to express "any one of these tags is enough".

For an image that does not meet the conditions, the lower left corner of the thumbnail shows on red the excluded tags it has, or 「缺 xxx」 (lacks xxx). Select it and the excluded tags are red and first in the panel; delete one (mark it Unwanted if the model added it) and the image stays. Missing tags are listed at the top as dashed "+ tag"; click to add.

Conditions are rules: images downloaded later and images whose tags change are judged again.

#### Picking images by hand

Selectable images are all kept by default; discard unwanted ones one by one with D. For the opposite, "keep only what I pick", click 「反选」 (Invert) to the right of the filter: kept and discarded swap, so everything becomes discarded, then restore the wanted ones one by one with D. Invert only touches selectable images, excluded ones are not affected; with a tag chosen in the list or text in the search box, only the matching images are inverted (the number on the button is how many will be inverted). It can be undone at the bottom of the page. 「重置」 (Reset) next to it restores everything discarded among these images, back to all kept; the number after it is how many will be restored.

Images discarded in the Duplicates step are recorded as duplicates and belong to Excluded; press D there to restore them. Images discarded in other steps are discarded by hand. Datasets curated before reasons were recorded: a discarded image that belongs to a suspected duplicate group counts as a duplicate.

The four steps share these operations:

- **Search**: the search box in the upper right filters the images of the current step by tag (several separated by spaces, `-tag` excludes, `*` wildcards and post ids are supported); press `/` to jump to the search box.
- **Select**: click to select, Ctrl+click to select several, Shift+click or Shift+arrow keys to select a range, Ctrl+A to select everything in the current filter.
- **Discard**: press D (or Delete), or use the button on the panel or in the upper right corner of the thumbnail, to discard / restore the selected images. With a single image, it moves to the next one after discarding.
- **Edit tags**: the panel on the right shows the tags of the selected image. The post's tags are in rows by category: click a tag to search for images with the same tag in the Images step, × deletes, the input adds (prefixes such as `artist:` and `character:` set the category). Tags added by the model are in a row of their own at the end (cyan): × marks one Unwanted (after striking it out, ↩ restores it), a click jumps to this tag in the Added tags step. With several images selected, edits apply to all of them; tags that only some images have show a count, and + completes them on all.
- **Full size**: double click or press space to view the original image, arrow keys to switch, Esc to close.

Duplicate removal has two stages. Danbooru often has several copies of one illustration: re-uploads at other sizes, textless versions, covers with a logo or title added, expression variants, versions without background and so on, and duplicates make a LoRA overfit to those few compositions.

1. **Automatic removal**: images whose 256-bit perceptual hash (pHash) is close, whose aspect ratio is the same and which show almost no difference when compared block by block after shrinking are taken as one image (scaling, re-encoding, slight colour changes), and only the one with the most pixels is kept. This stage only handles very certain cases; removed images take no part in what follows and can only be looked at under 「自动去除」 (Removed automatically) in the Duplicates step.
2. **Manual confirmation**: other related images are listed in groups, all kept until confirmed. There are three grounds for grouping, any one of which is enough:
   - **Parent and child posts**: posts under the same parent post on Danbooru (variants, textless versions, crops, images of one set). Recorded in `metadata.jsonl` at download; for old datasets, Danbooru is queried once at the first `--review`.
   - **Nearly identical image**: pHash distance within 80 (of 256 bits), such as an added logo or signature, expression variants, removed background.
   - **Similar image**: features from the copy detection model [SSCD](https://github.com/facebookresearch/sscd-copy-detection) (`sscd_disc_large`) find crops, new layouts and heavily changed versions that the hash does not recognise and that have no parent or child post on Danbooru. Images by one artist resemble each other anyway, so what is compared is not the similarity itself but how far it is above each image's "10th most similar image"; when both images already have parent or child relatives, they are not merged into one group only because they look similar.

   Parent and child posts are not necessarily duplicates (they can be different images of one set), and similar images include a few that only share a template or a composition; click Confirm to pass them. Preprocessing and training tell how many groups are waiting. A group with only one image neither discarded nor excluded counts as confirmed; when a newly downloaded image is related to confirmed images, their group becomes unconfirmed again.

Image features are only extracted at `--review` (on the GPU if there is one, about ten seconds for a few hundred images; on the CPU when memory is short or there is no GPU, which is a good deal slower); the result is cached in the dataset directory, and preprocessing and training only read the cache. The model is about 178MB and is downloaded to `.cache/sscd/` at first use. When parent and child posts cannot be queried, the model cannot be downloaded or the environment has no PyTorch, a notice is shown and detection goes on with the remaining grounds. Which images are trained on depends only on automatic removal, the two image conditions and what you discarded on the page; unconfirmed groups do not affect training. Automatic removal happens before exclusion: when an image is excluded, its pixel-identical copies are not used either. With `dedup: false` in the preset no duplicates are detected and the Duplicates step is empty.

Edited tags replace the tags in `metadata.jsonl` and take part in the image conditions and caption generation; click 「还原 tag」 (Restore tags) on the panel to restore them. Tags added by the model are not among them; whether they are wanted is recorded separately (see "Adding missing tags" below). Thumbnails are cached in `derived/<tag>/.thumbs/`.

On Colab, first run `from google.colab import output; output.serve_kernel_port_as_window(8765)` in one cell, then `!llk --review <dataset>`, and click the link in the output to open the page; interrupt the cell when done.

### Adding missing tags

Danbooru posts often lack tags, and what is not tagged gets learned as style in training. At start-up `--review` predicts the tags of every image with [PixAI Tagger v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0) and adds the general tags the model is confident about (confidence 0.5 or more) that the post does not have:

- It only adds; the post's own tags are neither deleted nor changed, and the model's results for characters, copyrights, artists and ratings are not used.
- Tags that count people (`1girl`, `solo`, `multiple girls` and so on) are not added.
- When the post already has a hair or eye colour tag, no other hair or eye colour is added.
- The model's vocabulary ends in May 2026. Added tags are checked with Danbooru once: tags renamed since get their current name, deprecated ones are not added.

The added tags are checked one by one in the Added tags step of the page and are also listed in the last row of the panel on the right; those marked Unwanted are recorded in `review.json` and are not added to that image again, and can be restored at any time. Tags you added by hand are not added twice, and post tags you deleted by hand are not brought back by the model. In the caption, added tags come after the original general tags, and they take part in the image conditions and `remove_tags` as well.

Prediction only happens at `--review`; the result is cached in the dataset directory, preprocessing and training only read the cache, and a notice is shown for images not predicted yet. The model is about 2GB, downloaded to `.cache/pixai_tagger/` at first use, and an interrupted download continues when run again. On an RTX 5090 an image takes about 0.07 seconds and about 2GB of GPU memory; without a GPU the CPU is used, which is much slower. When GPU memory is short, the model cannot be downloaded or the environment has no PyTorch, a notice is shown and the images not finished use only their original tags. `add_missing_tags: false` in the preset turns it off; a training started before this feature existed resumes without added tags.

## Preprocess: `-p` / `--preprocess`

```bash
llk -p hatsune_miku                                   # preview 5 random captions
llk -p hatsune_miku --limit 10                        # preview 10
llk -p hatsune_miku --output derived/hatsune_miku/anima   # create the training view
```

Creates captions in Anima's format from the images and tags left by `--review` (including added tags). Without `--output` it only previews; with `--output` it puts the selected images into the view directory as hard links (copies where those are not supported) and writes the captions. Training does this step by itself; running it alone is mainly to look at the captions first.

| Option | Meaning |
|---|---|
| `-c` / `--config PRESET` | Use a preset under `presets/` or a given YAML file, `presets/default.yaml` by default |
| `--trigger TEXT` | Trigger word, placed at the very front of the caption |
| `--remove-tags TAGS` | Tags to leave out of the caption, comma separated |
| `--include-images TAGS`, `--exclude-images TAGS`, `--dedup` / `--no-dedup` | Image selection options, only for datasets never opened with `--review` (see "[Curate a dataset](#curate-a-dataset---review)" above) |

## Train: `-t` / `--train`

```bash
llk -t hatsune_miku
llk -t hatsune_miku --trigger miku --max-steps 1500 --name miku_v1
```

Creates the training view and the diffusion-pipe configuration, then starts training. Before starting it shows the number of images, the amount of training, the buckets and so on, and starts only after confirmation.

| Option | Meaning | Preset key | Built-in default |
|---|---|---|---|
| `--name NAME` | Name of the output directory | | `<dataset>_<time>` |
| `--rank N` | LoRA rank | `adapter.rank` | 32 |
| `--lr X` | Learning rate; not allowed when the optimizer is Prodigy (see "[Estimating the learning rate](#estimating-the-learning-rate-prodigy)") | `optimizer.lr` | 2e-5 |
| `--max-steps N` | Total number of training steps (a step is one weight update from one batch) | `max_steps` | 2000 |
| `--micro-batch-size-per-gpu N` | Batch size | `micro_batch_size_per_gpu` | 4 |
| `--resolutions N[,N...]` | Training resolutions, comma separated (such as `768,1024`); with several, every epoch goes through all images once per resolution (see "[Buckets and repeats](#buckets-and-repeats)" below) | `dataset.resolutions` | 1024 |
| `--save-every-n-steps N` | Save the LoRA and the training state every N steps | `save_every_n_steps` | 200 |
| `--activation-checkpointing` / `--no-activation-checkpointing` | Activation checkpointing | `activation_checkpointing` | on |
| `--attention-backend NAME` | Attention backend: `flash`, `cudnn` or `fa4` (see below) | `attention_backend` | `flash` |
| `--auto-upload` / `--no-auto-upload` | Upload the training output after every save (see below) | `auto_upload` | off |
| `-y` / `--yes` | Skip the confirmation | | |

Precedence: command line > [preset](#presets) (`presets/default.yaml` by default) > built-in default. The preprocessing options (`-c`, `--trigger`, `--remove-tags`) apply to training as well; the image selection options (`--include-images`, `--exclude-images`, `--dedup`/`--no-dedup`) are settled at `--review` and reused in training, and only a dataset never opened with `--review` selects images by what training is given.

### Training output

```
output/<name>/
├── <name>.safetensors           the LoRA after all steps (already in ComfyUI's format)
├── <name>-<step>.safetensors    the LoRAs saved along the way, one more at every save
├── samples/                     preview images from each saved LoRA (only when `sample_count` is above 0)
├── stats.csv / <metric>.png     statistics of every step and the charts drawn from them (loss.png, grad_norm.png, and prodigy_d.png with Prodigy), updated at every save (see "[Statistics and charts](#statistics-and-charts-visual)" below)
├── run.json                     all settings used this time, reused when resuming
├── train.log                    the complete output of diffusion-pipe
├── dataset.toml / train.toml    the generated diffusion-pipe configuration
└── checkpoints/                 training state (deleted after a successful training), copies of the configuration, TensorBoard logs, NaN records
```

Latents and text embeddings are cached under `cache/` in the training view directory (`derived/<dataset>/anima/`). When the selected images, captions and buckets are unchanged, the next training uses the cache without encoding again; changed buckets are encoded again (about a minute for a few hundred images). Latents are stored once per resolution and the text cache is shared by all resolutions, so adding a resolution only encodes one more set of latents. Caches no longer used after the buckets or resolutions change are removed when the next training starts (not while another training is using this dataset). The LLM adapter is not trained by default (`model.llm_adapter_lr: 0`, the advice of Anima's author, as in the official example). The base model, the Qwen3 text encoder and the VAE are looked up under ComfyUI's `models/diffusion_models`, `models/text_encoders` and `models/vae` by default.

### Buckets and repeats

diffusion-pipe groups images into buckets by aspect ratio, and only images of one bucket can form a batch. llk reads the actual size of every image, simulates diffusion-pipe's bucketing rule (the nearest aspect ratio in log space) and writes up to 9 aspect ratios to `ar_buckets` in `dataset.toml`, chosen so that the cropped area plus the badly used images (see below) is smallest.

The length of each bucket is "images × `num_repeats` × `cache_shuffle_num`"; diffusion-pipe cuts it to a multiple of the batch size, and what is cut off are images left out. Both keys are under `train.dataset` in the preset and are written to `dataset.toml` as they are:

| Key | Effect | Values | Built-in default |
|---|---|---|---|
| `num_repeats` | Use every image this many times per epoch | an integer, or `auto` | `auto` |
| `cache_shuffle_num` | Create this many versions of each image's caption with the tags in shuffled order, each used once per epoch; 0 means no shuffling | an integer, or `auto` (equal to the batch size) | 0 |

- **The two multiply**: `cache_shuffle_num: 4` with `num_repeats: 4` is 16 uses of every image per epoch. When the product is a multiple of the batch size, no bucket has leftovers.
- **`num_repeats: auto`** takes the smallest value that achieves just that: the batch size without shuffling; 1 when `cache_shuffle_num` is already a multiple of the batch size, without going through everything once more.
- **When the product is 1** (`num_repeats: 1`, no shuffling), the leftovers are always the same images and are never used in the whole training; when the product is above 1 but not a multiple of the batch size, the leftovers are a few images used a few times less per epoch.
- **A bucket smaller than one batch**, when no image is dropped, puts the same image into one batch several times, so bucketing counts such a bucket as the same cost as dropping images and merges it into a neighbouring bucket where possible.
- **`cache_shuffle_num` shuffles the whole caption**; the trigger word, artist and character no longer stay at the front. Each order is encoded once, so changing it regenerates the latent and text caches. `num_repeats` does not affect the caches.
- **Several resolutions**: with several in `resolutions`, every bucket exists once per resolution, each copy holds all images of the bucket and is cut to a multiple of the batch size on its own, and the images of one batch have the same resolution. The uses of every image per epoch are multiplied by the number of resolutions, and so are the steps of an epoch; the value of `num_repeats: auto` stays the same. At most 3 (diffusion-pipe's limit), at least 16 apart. The width and height of each copy have "an area equal to the square of the resolution, both sides multiples of 16", for example a 2:3 bucket is 832×1248 at 1024 and 416×624 at 512.
- **Epochs get longer**: an epoch of diffusion-pipe uses every image the number of times above, and has correspondingly more steps. llk trains by `max_steps`, and the "about how many times each image is used" shown before starting already accounts for this.

The Buckets step of the `--review` page shows every bucket by the same rule as you go; when there are leftovers you can decide there which images to remove or add, and a notice is also shown before training starts. A training started before these two keys became settings resumes with `num_repeats: 1`.

### Interrupt and resume: `-r` / `--resume`

```bash
llk --resume miku_v1
```

Every LoRA saved during training is put into `output/<name>/` at once, so it can be tried without waiting for the training to end; press Ctrl+C at any time to interrupt. The training state (optimizer, position in the data) is saved together with the LoRA every `save_every_n_steps` steps, and only the latest one is kept; after an interruption `--resume <name>` continues from the most recently saved state, repeating at most that many steps. Resuming reuses all settings in `run.json`, and options such as `--max-steps` and `--lr` can no longer be changed; when the dataset, the curation result or the base model differ from the start, resuming is refused. The training state is deleted after training ends successfully.

### Statistics and charts: `visual`

The loss on the progress bar is the mean of the most recent steps, written as 「近 N 步 loss」 (loss of the last N steps). The loss of a single step mainly jumps with the timestep (noise level) drawn for that step, and a difference of several times is normal; the direction only shows after averaging.

At every save of the LoRA, llk writes the statistics up to that step to `output/<name>/`, and once more when training ends, is interrupted or fails; with `auto_upload` on they are uploaded together with the LoRA:

- `stats.csv`: one row per step; the columns are `step` and the metrics recorded in training: `epoch`, `loss`, `grad_norm` (gradient norm), `timestep` (the mean timestep of the samples in this step's batch, 0 to 1, larger means more noise), `skipped` (1 means this step's gradients had NaN/inf and the weights were not updated); with the Prodigy optimizer also `prodigy_d` (its step size estimate). The loss and gradient norm of a single step mainly follow `timestep`; to compare two stretches of training, group by it first, which is cleaner than comparing means directly. To smooth differently or to compare with another training, draw from this data yourself.
- `loss.png`: the light line is the loss of every step, the dark line the mean of the last N steps, with N in the legend. The whole curve is averaged with the N at the time of drawing, and its right end is the number on the progress bar; so in charts saved later, the earlier part of the curve is flatter than it was drawn then. The vertical axis only spans the middle 90% of the single-step values; what jumps higher or lower is drawn up to the frame.
- `grad_norm.png`: the gradient norm of every step before clipping, again light single-step values and a dark mean of the last N steps. An occasional step is more than ten times the usual, and these spikes are what one wants to see, so the vertical axis is logarithmic and every step is drawn inside the chart, none cut off. The dashed red line is the gradient clipping threshold (1.0): in the steps above it, the gradient is scaled down to 1.0 before the weights are updated. The line is not drawn when the largest step is below a tenth of the threshold. A step whose gradients are NaN/inf (see "[When NaN appears](#when-nan-appears)") is a gap in the chart.
- `prodigy_d.png`: only with the Prodigy optimizer; its step size estimate d on a logarithmic axis (see "[Estimating the learning rate](#estimating-the-learning-rate-prodigy)").

Which charts are drawn and how they are averaged is set in the `visual` section of the preset:

| Key | Effect | Built-in default |
|---|---|---|
| `charts` | Which metrics to draw, one `<metric>.png` each; any column of `stats.csv` other than `step` can be given; `[]` only saves `stats.csv`; a metric not recorded in this training gets no chart | `[loss, grad_norm, prodigy_d]` |
| `average_fraction` | The averaging window N as a share of the steps recorded (0 to 1). Larger is flatter, smaller reacts faster | 0.1 |
| `average_min_steps` | The least number of steps N takes; with 0 for the key above, N is fixed at this many steps | 10 |

With the defaults N is 20 at step 200 and 200 at step 2,000; the longer the training, the flatter the curve. This section only affects the progress bar and the charts, not training or `stats.csv`; like the other settings it is recorded in `run.json` and reused when resuming.

A resumed training continues the record from before the save point, so the curve is continuous; for a training started before this feature existed, the curve after resuming starts at the step it resumed from. Whether the loss falls only tells whether training has gone wrong; how well it draws still has to be judged from the preview images.

### Per-step log: `train.log`

Every step has a line `[loralake] step` in `train.log`, like this:

```
[loralake] step 1200 epoch 3 loss 0.0834 grad_norm 0.0412 lora_max 0.118 d 3.2e-05 t 0.512,0.087,0.933,0.401 images danbooru_1234567,danbooru_2345678,uncond,danbooru_3456789
```

In order: the step, the epoch, the loss, the gradient norm before clipping, the largest LoRA weight, Prodigy's step size estimate (`d`, only with the Prodigy optimizer), and the timestep (`t`) and image (`images`, the image's file name without extension) of every sample in the batch.

- `t` and `images` are both comma separated and in the same order, so the images behind a spike at some step can be looked up.
- For samples whose caption was removed by `uncond_fraction`, diffusion-pipe no longer carries which image they are, and the image column says `uncond`.
- A line at the start of the log gives the random seed of this run; training again with the environment variable `LORALAKE_SEED=<seed>` reproduces the same random numbers.

### Preview images during training: `sample_count`

With `sample_count` above 0 in the preset's `train`, after every save of the LoRA llk starts another process that renders this many images with the LoRA just saved and puts them under `output/<name>/samples/`, named `<LoRA file name>-<number>.png` (such as `miku_v1-000400-1.png`); the final LoRA after training gets a set too. With `auto_upload` on, the images are uploaded when they are done.

- Images are rendered with the ComfyUI that comes with diffusion-pipe, sampler er_sde, `sample_steps` steps, CFG `sample_cfg`, and match images made in ComfyUI with the same parameters.
- Positive prompts are given in `sample_prompts` and used in turn; without them, a fixed few captions are picked from the training set. `sample_positive` is the shared part put in front of every positive prompt, for quality words. The negative prompt is in `sample_negative`, shared by all images, and defaults to the one recommended on Anima's model card. Leaving either empty means it is not used.
- The seed of each image is in `sample_seeds` (such as `[1, 2, 3, 4]`, as many as `sample_count`); without it they are 1, 2, 3, ... Prompts and seeds stay the same from save to save, so the effect of different step counts can be compared directly.
- The width and height of the images take the aspect ratio with the most images in the training set, with the same area as the training resolution; with several resolutions the largest is used.
- `sample_start_step` (`0` by default): start rendering preview images from this step (inclusive). Earlier saves still save and upload the LoRA as usual without rendering previews or pausing training; if greater than `max_steps`, all previews (including the final LoRA) are skipped.
- `sample_baseline` (on by default): before training starts, render a baseline set of preview images with the base model alone (`<name>-000000-<number>.png`) for direct comparison against later checkpoints; VRAM is freed before training begins, and `--resume` skips re-rendering it.
- `sample_pause` (on by default): while rendering, training waits between two steps and gives up its cached GPU memory, and goes on when this save's images are done, so rendering and training do not compete for GPU memory. Turned off, both run at the same time, which takes another base model's worth of GPU memory and slows both down.
- When rendering fails, for lack of GPU memory or other reasons, only a notice is shown and training is not affected; the log is in `samples/sample.log`. Training waits at most "120 seconds + 60 seconds per image" and goes on by itself after that.
- `sample_preload` (on by default): the base model, text encoder and VAE used for rendering are loaded when training starts and kept, so they are not loaded again at every save (measured to save about 20 seconds each time). The models stay in main memory (about 6 GB), take GPU memory only while rendering and go back to main memory afterwards, leaving the GPU memory to training. When main memory is tight (on Colab, for example) turn it off, and the models are loaded for each rendering and released afterwards.

### Upload during training: `auto_upload`

With `auto_upload: true` in the preset's `train` (or `--auto-upload` when training), after every save of the LoRA and the training state (every `save_every_n_steps` steps) llk syncs the whole training output directory to `output/<name>/` in `HF_REPO` in the background, with the same effect as [`llk --upload <name>`](#through-hugging-face---upload----fetch), and training does not stop to wait for the upload. A LoRA saved along the way is `output/<name>/<name>-<step>.safetensors` in the repository and can be downloaded and used directly. After training ends, the final result is uploaded once more (the finished LoRA, with the training state deleted). When training in a computing centre, a run that breaks off can still be fetched with `llk --fetch <name>` at its most recent save and resumed on another machine with `llk --resume`.

- Before training starts it connects to Hugging Face and checks `HF_API_KEY` (needs write permission); when it cannot connect, training does not start, and `--no-auto-upload` turns it off.
- A failed upload (the network went down, for example) only shows a notice and does not affect training; the next save syncs again. When another save comes before the last upload has finished, it waits for that one and then uploads the latest.
- Interrupting training with Ctrl+C does not upload again; run `llk --upload <name>` by hand if needed. When training fails, the result at that moment is uploaded.
- Resuming reuses the setting from when training started, and it can be changed with `--auto-upload` / `--no-auto-upload`. The only options that can be changed when resuming are this one and `--attention-backend`.
- Before uploading, a snapshot is made under `output/.hf-upload/` (large files as hard links, taking almost no space) and deleted after the upload.

### When NaN appears

Now and then the computation of a step overflows and gives NaN/inf gradients; if these update the weights, all weights of the LoRA become NaN and every LoRA saved afterwards draws black images. So every step checks the gradients before updating the weights, and when NaN/inf appears:

- The update of this step is skipped and training goes on. The weights and the optimizer's momentum are left alone, and no weight decay is applied; the step count and the learning rate advance as usual, as if this step's batch had not taken part in training.
- `train.log` gets a line `[loralake] skipped step <step>`, the progress bar shows 「NaN 跳过 N 步」 (N steps skipped for NaN), and the terminal reports the total number of skipped steps when training ends.
- `output/<name>/checkpoints/nan_events/` gets a `.json` with the step, the timesteps t, the loss, the images used in this step and the layers whose gradients went wrong.
- When 10 steps in a row are NaN/inf, training stops: that means something is wrong with the weights or the settings, and going on would be idle running. The weights are still good at this point, and `llk --resume <name>` continues from the most recently saved training state, with another `--attention-backend` for example.

One known source is the cuDNN attention backend that PyTorch uses by default on H100/H200/B200/B300, whose backward pass occasionally produces NaN ([pytorch/pytorch#196678](https://github.com/pytorch/pytorch/issues/196678)). The default `attention_backend: flash` turns it off and uses flash attention instead; the start of `train.log` has a line 「注意力后端: flash」 (attention backend: flash).

### Estimating the learning rate: Prodigy

With `optimizer.type` set to `Prodigy` and `adapter.dtype` set to `float32` in the preset, the learning rate no longer has to be found by trial: it starts from a very small step size (1e-6) and estimates a suitable step size d during training. The implementation is the one diffusion-pipe takes from [pytorch_optimizer](https://github.com/kozistr/pytorch_optimizer); its formulas for estimating the step size and updating the weights are those of the [official Prodigy](https://github.com/konstmish/prodigy).

- `optimizer.lr` has no effect; llk always gives it a learning rate of 1 (the authors' advice), and `--lr` is not allowed on the command line either. When it learns too fast or too slowly, change `optimizer.d_coef`: the estimated step size is multiplied by it, 0.5 or 2 for example.
- `warmup_steps` can be 0, or left as it is: llk always turns on `safeguard_warmup`, so that the warm-up does not make it overestimate the step size. `bias_correction` is turned on as well; these two together with `weight_decay: 0.01` are the authors' advice for training diffusion models.
- `model.llm_adapter_lr` must be 0: it uses one step size for all parameters and cannot give the LLM adapter a learning rate of its own.
- `adapter.dtype` must be `float32`; `bfloat16` is an error. The other optimizers have Kahan summation, so very small updates to bf16 weights are not rounded away; Prodigy does not.
- The progress bar gets an item `d`, `stats.csv` a column `prodigy_d`, drawn as `prodigy_d.png`. d times the learning rate (1, smaller during warm-up) is the actual step size and can be compared with `optimizer.lr` of a hand-set learning rate.
- Gradient clipping, skipping the update at NaN, and resuming work as with the other optimizers; d is saved with the training state.

### Attention backend: `attention_backend`

All of Anima's attention goes through PyTorch's `scaled_dot_product_attention`; which implementation computes it can be chosen with `attention_backend` in the preset's `train`, or with `--attention-backend` when training or resuming:

| Value | Implementation | GPUs | Notes |
|---|---|---|---|
| `flash` (default) | The FlashAttention-2 built into PyTorch | all | The backend used all along |
| `cudnn` | cuDNN | A100, RTX 30 and newer | Has the NaN gradient problem described above; a step that hits it is skipped |
| `fa4` | [FlashAttention-4](https://github.com/Dao-AILab/flash-attention) (the `flash-attn-4` package) | H100/H200 and B200/B300 only | The package is still a pre-release; kernels are compiled on the spot at first use |

- With `cudnn` or `fa4`, before the model is loaded one forward and backward pass is run with this backend alone, in the shape of the DiT's self-attention (bf16, no mask). If this GPU or this set of versions cannot run it, training stops within the first few seconds with the reason in `train.log`; set `attention_backend` back to `flash`.
- The chosen backend comes first; calls it cannot handle (those with a mask, for example) are passed by PyTorch to the other backends in the original order.
- When a backend goes wrong in the middle of training, resume with another one: `llk --resume <name> --attention-backend flash`. `run.json` still records the backend from when training started, so every later resume needs this option again.
- `fa4` needs `flash-attn-4`. The Docker image has it; an environment set up by `install.sh` needs it installed by hand: `pip install -e '.[fa4]' -c env/constraints.txt`.
- Which one is faster depends on the GPU and the cuDNN version; there are no ready numbers, so run a few dozen steps with each on your own machine and compare `iter time` in `train.log`.

## Presets

A preset is a YAML file under `presets/` in the data directory, with the three sections `preprocess`, `train` and `visual`; only the keys to change need to be written, the rest use the built-in defaults. In `train`, apart from `attention_backend`, `sample_*` and `auto_upload`, the key names and the tables they are in (`model`, `adapter`, `optimizer`) are the same as in diffusion-pipe's configuration file, with the same meaning; `dataset` corresponds to its dataset configuration file, where `num_repeats` and `cache_shuffle_num` have the additional value `auto`. Command line options take precedence over the preset. Choose one with `-c name`, for example `presets/style.yaml` is `-c style`; without `-c`, `presets/default.yaml` is used.

All keys and their built-in defaults:

```yaml
preprocess:
  trigger: ""
  # The next four decide which images are used; they take effect at --review and are recorded in the dataset.
  # For a dataset opened with --review, -p / -t reuse the values from then.
  # The first two can be edited on the --review page; what is written here is only the initial value of the
  # first --review. Tags may contain * wildcards.
  include_images: []     # only images with all of these tags are trained on, such as [solo]
  exclude_images: []     # images with any of these tags are not trained on, such as [ai-generated, lowres, sketch]
  min_size: 0            # minimum equivalent square side length (width * height >= min_size^2), 0 disables it
  dedup: true             # remove duplicates (automatic removal of pixel-identical images)
  add_missing_tags: true  # put the tags the model added at --review into the caption
  remove_tags: []         # tags to leave out of the caption
  prefix_tags: []         # tags put in front of the caption (after the trigger word)
  meta_tags: [highres, absurdres, incredibly_absurdres, lowres, official_art, anime_screenshot,
              game_cg, scan, traditional_media, novel_illustration, jpeg_artifacts]
                          # meta tags written to the caption; other meta tags are left out
  include_rating: true    # put safe / sensitive / nsfw / explicit into the caption
  include_year: true      # put "year 2025" in
  include_artist: true    # put "@artist name" in

train:
  max_steps: 2000         # total number of training steps; a step is one weight update from one effective batch
  micro_batch_size_per_gpu: 4   # per-GPU micro-batch size (effective batch = micro_batch_size_per_gpu * gradient_accumulation_steps)
  gradient_accumulation_steps: 1 # gradient accumulation steps
  lr_scheduler: constant  # learning rate schedule: constant, cosine or linear
  ema_decay: 0            # CPU fp32 EMA decay for LoRA weights (e.g. 0.99), 0 disables EMA
  huber_delta: 0          # > 0 switches MSE to Huber loss to dampen outlier spikes, 0 uses MSE
  save_every_n_steps: 200 # save the LoRA every this many steps; llk saves the training state too (for --resume); always saved at the end
  activation_checkpointing: true   # activation checkpointing: true (full recompute), false (none), selective (full SAC), selective:1..6 (keep top-N highest-value ops)
  uncond_fraction: 0      # share of samples trained with an empty caption
  compile: false          # compile the model with torch.compile: the first step takes about half a minute longer, every step after is faster; results are not bit-identical to the uncompiled model
  dataset:
    resolutions: [1024]   # training resolutions, 1 to 3 of them (such as [768, 1024]); every epoch goes through all images once per resolution
    num_repeats: auto     # how many times each image is used per epoch; auto takes the value that fills every bucket's batches (see "Buckets and repeats")
    cache_shuffle_num: 0  # cached caption permutations per image keeping the structured prefix fixed; 0 is none, auto equals the batch size
    shuffle_tags: false   # shuffle general tags on every step keeping the structured prefix fixed (requires cache_text_embeddings: false)
    tag_dropout: 0        # probability of dropping each general tag per step (requires cache_text_embeddings: false)
    max_buckets: 9        # maximum number of buckets allowed in automatic planning (1 to 16)
    min_bucket_size: 0    # minimum images per bucket; smaller buckets merge into adjacent ones (0 uses smart regularization)
    ar_buckets: []        # explicit aspect ratio list (skips automatic search when non-empty; also editable in --review)
  adapter:
    rank: 32
    dtype: bfloat16       # precision of the LoRA weights while training: bfloat16 or float32. The optimizer's state follows it; float32 takes a little more GPU memory.
                          # The saved LoRA is always bf16, and so is the forward pass
    exclude_modules: []   # substrings or regexes of Linear modules to exclude from LoRA, such as [adaln_modulation]
  optimizer:
    type: adamw_optimi    # also StableAdamW, AdamW8bitKahan, or Prodigy, which estimates the learning rate itself (needs adapter.dtype: float32, see "Estimating the learning rate")
    weight_decay: 0.01    # weight decay
    d_coef: 1             # Prodigy only: its estimated step size is multiplied by this
    # The next three only matter when the learning rate is set by hand; with type Prodigy they can be left alone
    lr: 2.0e-5            # learning rate, not used by Prodigy. The advice of Anima's author: start a rank 32 LoRA at 2e-5 and adjust by the results
  warmup_steps: 0         # the learning rate rises linearly from near 0 over this many steps at the start (diffusion-pipe's example configuration has 100); can be 0 with Prodigy
  model:
    llm_adapter_lr: 0     # learning rate of the LLM adapter, 0 does not train it (the author's advice; only worth trying with a lot of data and many new concepts); must be 0 with Prodigy
    shift: 3              # timestep shift (3 matches Anima's inference schedule); above 1 trains noisier timesteps more, 1 is no shift
    flux_shift: false     # resolution-adaptive timestep shift computed from each batch's latent spatial size; overrides shift when true
    cache_text_embeddings: true # pre-cache text embeddings; set false for online encoding with shuffle_tags / tag_dropout
  attention_backend: flash   # attention backend: flash, cudnn or fa4 (see "Attention backend")
  sample_count: 0         # how many preview images to render after every save of the LoRA, 0 is none (see "Preview images during training")
  sample_start_step: 0    # start rendering preview images from this step (inclusive), 0 renders at every save; > max_steps skips all previews
  sample_baseline: true   # render a base-model baseline set (<name>-000000-<number>.png) before training starts
  sample_prompts: []      # positive prompts of the preview images (a list), used in turn; without them a fixed few captions are picked from the training set
  sample_positive: "masterpiece, best quality, score_7"
                          # the shared part put in front of every positive prompt, for quality words; empty adds nothing
  sample_negative: "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration"
                          # negative prompt of the preview images, shared by all; empty uses none
  sample_seeds: []        # seed of each preview image, such as [1, 2, 3, 4], as many as sample_count; without it 1, 2, 3, ...
  sample_steps: 30        # sampling steps of the preview images
  sample_cfg: 4.5         # CFG of the preview images
  sample_preload: true    # load the models for rendering when training starts and keep them; off loads them for each rendering and releases them afterwards
  sample_pause: true      # pause training while rendering and go on when the images are done; off runs both at the same time
  auto_upload: false      # upload the training output to HF_REPO in the background after every save (see "Upload during training")

visual:                   # which charts to draw from the training statistics (see "Statistics and charts")
  charts: [loss, grad_norm, prodigy_d]  # which metrics to draw at every save; timestep, epoch and skipped can be given too
  average_fraction: 0.1   # how many recent steps the mean on the progress bar and the charts takes: this share of the steps recorded
  average_min_steps: 10   # the least number of steps this mean takes; with 0 for the key above it is fixed at this many steps
```

The [presets/default.yaml](presets/default.yaml) shipped with the repository is the one the author uses, and differs quite a bit from the built-in defaults above:

- The optimizer is Prodigy (`d_coef: 2`), with `adapter.dtype: float32`, `exclude_modules: [adaln_modulation]`, `warmup_steps: 100`, `lr_scheduler: cosine` and `ema_decay: 0.99`.
- 10000 steps, `micro_batch_size_per_gpu: 8`, a save every 500 steps, `compile: true`, `uncond_fraction: 0.1`, `model.shift: 3`, `attention_backend: cudnn`.
- Online text encoding (`cache_text_embeddings: false`) with prefix-preserving `shuffle_tags: true` and `tag_dropout: 0.1`.
- 5 preview images at every save; the prompts name specific characters and need to be replaced with your own.
- AI images, low quality images and images smaller than `min_size: 512` are excluded, and captions have no rating / year / artist.

Without `-c` this file is used, not the built-in defaults; change it to suit your needs.

## Moving data between machines

### Pack a dataset: `--pack` / `--unpack`

```bash
llk --pack hatsune_miku                         # creates datasets/hatsune_miku.tar.zst
llk --unpack hatsune_miku                       # unpacks datasets/hatsune_miku.tar.zst to datasets/hatsune_miku/
llk --unpack /path/to/hatsune_miku.tar.zst      # or give the path of the archive
```

Packs the whole dataset directory (images, captions, `metadata.jsonl`, `review.json` and so on, skipping half-downloaded `.part` files) into one tar + zstd archive under `datasets/`. The images are WebP and hardly get smaller; packing is mainly for copying and uploading. The archive carries a checksum, and damage in transfer is reported when unpacking.

The result and caches of `--review` (`review.json`, the hashes and image features of duplicate detection, the predictions for added tags) are in the dataset directory and travel with the archive. These caches recognise images by file size and modification time; the archive records modification times to the nanosecond and restores them as they were, so training on another machine needs neither duplicate detection nor tagging again, nor those two models. The training view and the latent cache (under `derived/`) are not in the archive; the first training on another machine encodes once again.

When unpacking, the dataset name is taken from the archive's contents. If the target exists it asks first and replaces it entirely after confirmation (`-y` skips the question); a failed unpacking leaves the existing dataset untouched.

`llk --upload` packs and uploads by itself and `llk --fetch` downloads and unpacks by itself, so going through Hugging Face needs no packing by hand.

### Through Hugging Face: `--upload` / `--fetch`

Moves training output and datasets between machines, for example to bring results home after training in a computing centre. It goes through your own private Hugging Face repository:

```bash
llk --upload                         # all training output under output/ → output/ in the repository
llk --upload kincora_20261126-1645   # one training output output/<name>/ → output/<name>/ in the repository
llk --upload kincora                 # a dataset: packed and uploaded to datasets/kincora.tar.zst in the repository
llk --upload run_a run_b             # several names are uploaded one after another

llk --fetch kincora_20261126-1645    # output/<name>/ in the repository → local output/<name>/
llk --fetch kincora                  # datasets/kincora.tar.zst in the repository → datasets/, and unpacked
```

- It uses `HF_API_KEY` from `config`, needs no login in a browser, and the token does not expire. Uploading needs write permission; a machine that only fetches can use read permission (create a Write token at <https://huggingface.co/settings/tokens>, or a Fine-grained one with write permission to your own repository).
- The repository is `<user name>/loralake` by default, a private dataset repository created when it does not exist; `HF_REPO` sets another.
- When uploading, a name is first looked up among the training output under the local `output/`, then among the datasets; when fetching, among the training output and datasets in the repository, and what the repository has is listed when nothing is found. It asks before overwriting local content; `-y` skips that.
- Training output is uploaded as a whole directory; an interrupted training still has its training state in the directory and can be resumed on another machine. `output/<name>/` in the repository is kept the same as the local one: files deleted locally (old training state replaced by a new one, training state deleted after training completes) are deleted in the repository too. Without a name, every training output under `output/` is uploaded in turn, after listing their sizes and asking once; unchanged files are not uploaded again, so it can be run again at any time.
- For uploading during training see [`auto_upload`](#upload-during-training-auto_upload) above.
- After an interruption run the same command again: unchanged large files are not uploaded again, and fetching continues where it stopped (temporary directories `output/.hf-fetch` and `datasets/.hf-fetch`). `PROXY` from `config` is used. In many computing centres only the login node has internet access; run it there.
- Fetched training output replaces the local directory of the same name; an interrupted training can be continued with `llk --resume <name>` right after fetching.

### Moving to another machine

After `git clone` + `./install.sh` (or Docker) on the new machine, go through the contents of the [data directory](#data-directory) one by one:

- `config`: copy it from the old machine and change paths such as `COMFY_MODELS_PATH` for the new one; or fill it in again from `config.example`
- `datasets/`: for datasets still needed, copy `datasets/<tag>/` (with something that keeps modification times, such as `cp -a` or `rsync -a`, otherwise the caches of duplicate detection and added tags become invalid), or `llk --upload` on the old machine and `llk --fetch` on the new one; a dataset whose download was interrupted continues with `llk -d` after copying
- `presets/`: remember to commit or copy the `presets/*.yaml` you changed
- `output/`: training output to keep or to resume, copied or moved through `--upload` / `--fetch`
- `derived/` and `.cache/` need no copying: the former is regenerated in training, the latter is downloaded again by itself
- Put the model files under ComfyUI's `models/` on the new machine, or point to them with `ANIMA_*`; or run `./install_models.sh` to download them from Hugging Face

## Code layout

```
loralake/
├── cli.py         command line: option definitions, dispatch to commands/, errors and exit codes handled in one place
├── commands/      one module per operation: printing, confirmation, putting the layers below together (download, preprocess, review, train, archive, hub)
├── manifest.py    reading and writing run.json (resuming relies on it to reuse the settings from the start of training)
├── presets.py     reading and type checking presets, command line options overriding presets
├── core/          shared parts: config, error types and exit codes, terminal output, dataset records, buckets, HTTP requests, file tools, background queue
├── download/      -s / -d: Danbooru API (booru/), HF mirror (mirror), downloader (downloader)
├── preprocess/    --review / -p: curation result (curation), duplicates (dedup, using the hashes of fingerprint and the image features of lookalike),
│                  added tags (missing_tags, using the tagging model's predictions tagger and its network tagger_model),
│                  image selection (selection), captions (anima), training view (views), the server of the review page (review) and
│                  the page itself (review_page/: one script per step, under steps/)
├── train/         -t / -r: the training run (session), paths in the training output directory (layout),
│                  diffusion-pipe's process and files (diffpipe), its output format (logparse), progress display (progress),
│                  the metrics of every step taken from the log (metrics),
│                  the NaN check inside the training process (guard), preview images (preview, sample),
│                  model lookup (models), configuration generation (settings), conversion of old settings (legacy)
├── transfer/      packing and unpacking (archive), the Hugging Face repository (hub), upload during training (auto_upload)
└── visual/        statistics and charts, independent of training: the table of metrics with one row per step and the trailing mean (stats),
                   charts (charts, one class per kind of chart), the visual section of the preset (settings);
                   which metric is drawn how is decided by train/metrics
tests/             unit tests, done in a few seconds, no GPU or network needed
```

Dependencies go one way only: `core` ← `visual` ← `download` / `preprocess` / `train` / `transfer` ← `presets` ← `manifest` ← `commands` ← `cli`, and the four packages in the middle do not depend on each other (`tests/test_layering.py` checks this). These four packages only do the work and raise errors (all derived from `core.errors.LoralakeError`) and do not decide exit codes; notices, confirmations and exit codes are all in `commands/` and `cli.py`.

diffusion-pipe is a submodule under `third_party/`, tracking [Zhou-London/diffusion-pipe](https://github.com/Zhou-London/diffusion-pipe): on top of [upstream](https://github.com/tdrussell/diffusion-pipe) it adds per-step overhead reductions, cross-epoch batch shuffling, online prefix-preserving tag shuffling and dropout, empty-prompt mask alignment, top-biased LANCZOS cropping and LoRA EMA. `train/guard.py` selects the attention backend and hooks gradient monitoring and preview pauses when the training process starts, and the regular expressions in `train/logparse.py` are all of diffusion-pipe's output format that llk depends on; when the training progress is displayed wrongly after updating the submodule, look there first.

Checks after changing the code (`pip install -e ".[dev]"` installs mypy and pytest):

```bash
mypy
```

```bash
pytest
```

## Changelog

### 2026-12-07

- **Batch shuffling & bucketing**: Reshuffle samples and inter-bucket batches every epoch and every `num_repeats` pass without intra-batch duplicates (with persistent seed across `--resume`); deduplicate `plan_buckets` candidates by `16px`-quantized pixel dimensions, suppress micro-bucket fragmentation, add `max_buckets` / `min_bucket_size` / `ar_buckets`, and support interactive bucket tuning and one-click neighbor merging in `--review`.
- **Conditioning & empty-prompt alignment**: Fix all-zero `attention_mask` on empty prompts (`uncond_fraction`) to match ComfyUI inference; support online text encoding (`model.cache_text_embeddings: false`) with per-step prefix-preserving `shuffle_tags` and general `tag_dropout`.
- **DiT training optimizations**: Default `model.shift` to `3.0` and add resolution-adaptive `model.flux_shift`; support substring/regex `adapter.exclude_modules` (e.g. `adaln_modulation`); expose `gradient_accumulation_steps`, `lr_scheduler` (`cosine` / `linear` scaled over `max_steps`), `huber_delta`, and zero-VRAM CPU fp32 `ema_decay`.
- **Preprocessing & concurrency safety**: Transpose EXIF orientation end-to-end, switch training crops to `LANCZOS` with top-biased portrait framing (`centering=(0.5, 0.25)`), add `preprocess.min_size` (`--min-size`), and acquire exclusive view locks before materializing shared views.

### 2026-12-05

- Multi-resolution training, per-step `stats.csv` logging, and metric charts.
- Prodigy adaptive step-size optimizer, `float32` LoRA training weights, gradient norm charts, and per-step timestep / image logging.

### 2026-12-04

- Interactive `--review` curation conditions, model-predicted tag review, and bucket/repeat planning.
- Non-destructive NaN/inf gradient step skipping and `flash` / `cudnn` / `fa4` attention backend selection.

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1e3a8a,50:0e7490,100:0891b2&height=90&section=footer" width="100%" alt="" />
</div>
