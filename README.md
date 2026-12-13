<div align="center">
  <h1>Articulated Object Reconstruction from Rest-State Observation</h1>
  <h3>ECCV 2026</h3>
  <p align="center">
    <a href="https://da-eun07.github.io/">Daeun Lee</a>,
    <a href="https://jaeah.me/">Jaeah Lee</a><sup>*</sup>,
    <a href="https://www.linkedin.com/in/woosung-kim-21958b17b/">Woosung Kim</a><sup>*</sup>,
    <a href="https://www.haebeom.com/">Haebeom Jung</a>,
    <a href="https://jaesik.info">Jaesik Park</a>
    <br />
    Seoul National University
    <br />
    <sup>*</sup>Equal contribution
  </p>
  <a href="https://da-eun07.github.io/rest2art/"><img src="https://img.shields.io/badge/Project_Page-website-green?logo=googlechrome&logoColor=white"/></a>
  <a href="https://arxiv.org/abs/2607.27749"><img src="https://img.shields.io/badge/arXiv-2607.27749-B31B1B?logo=arxiv&logoColor=white"/></a>
  <a href="https://github.com/SNU-VGILab/Rest2Art"><img src="https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white"/></a>
  <a href="https://huggingface.co/datasets/da-eun07/rest2art"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-rest2art-yellow"/></a>
  <a href="https://huggingface.co/da-eun07/rest2art-models"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-rest2art--models-yellow"/></a>
</div>

<br/>

<p align="center">
  <img src="assets/teaser.gif" alt="teaser">
</p>

<br/>

**Rest2Art** reconstructs multi-part articulated objects (part geometry and joint parameters) from a
single rest-state (closed) observation, without observing any motion. It combines pretrained
models: a video diffusion model generates videos of the parts moving, and the joints are estimated
by fitting that motion to the object's mesh.

## Setup

Reference environment: Linux x86-64, **Python 3.12, PyTorch 2.8.0, CUDA 12.8**, tested on a single
**NVIDIA H200**. Video generation (Wan2.2) needs the most memory, with a peak of 93,257 MiB on an
H200, so use a GPU with **at least 96 GB** of VRAM.

Clone with submodules (SAM 3, CoTracker3 and our 2D Gaussian Splatting fork are pinned under
`submodules/`), then run `setup.sh` to create the conda env and install everything:

```bash
git clone --recursive https://github.com/SNU-VGILab/Rest2Art.git rest2art && cd rest2art
bash setup.sh
conda activate rest2art
```

`setup.sh` also builds the 2DGS CUDA extensions. They are needed only for multi-view input, where
the mesh is reconstructed with 2DGS, and they require `nvcc`. Skip them with
`SKIP_2DGS=1 bash setup.sh`, and skip video generation (LightX2V) with `SKIP_VIDEO=1`.

**FlashAttention-3 (optional).** Speeds up attention on H100/H200 GPUs. Without it, the code uses
FlashAttention-2 if installed, otherwise PyTorch SDPA. It needs the CUDA toolkit (nvcc) and takes
about 3 hours to build. Build it in the `rest2art` env:

```bash
conda activate rest2art
export CUDA_HOME=/usr/local/cuda        # if nvcc is not already on PATH
git clone https://github.com/Dao-AILab/flash-attention && cd flash-attention
git checkout cb213fc && cd hopper && MAX_JOBS=4 pip install . --no-build-isolation && cd ../..
```

Part-graph prediction calls the OpenAI API, so put your `OPENAI_API_KEY` in `.env` before running.

## Checkpoints

Download the Wan2.2 weights into `ckpt/`:

```bash
hf auth login

hf download da-eun07/rest2art-models --local-dir ckpt/rest2art-models
bash ckpt/rest2art-models/wan2.2-i2v-loras/scripts/download_assets.sh ckpt/Wan-AI

# render the LightX2V config with absolute LoRA paths for this machine
python ckpt/rest2art-models/wan2.2-i2v-loras/scripts/render_config.py \
    --repo ckpt/rest2art-models/wan2.2-i2v-loras \
    --base ckpt/Wan-AI/Wan2.2-I2V-A14B \
    --out  ckpt/rest2art-models/wan2.2-i2v-loras/config.local.json
```

SAM 3 (`facebook/sam3`), Qwen3-VL (`Qwen/Qwen3-VL-8B-Instruct`) and CoTracker3
(`facebook/cotracker3`) are downloaded to the Hugging Face cache on first run.

```
rest2art/
├── .env
├── ckpt/                 # manually downloaded Wan2.2 weights
│   ├── rest2art-models/  # our LoRAs + config
│   └── Wan-AI/           # Wan2.2-I2V-A14B base, T5, VAE
└── ...
```


## Usage

Download the ACD rest-state renders and the videos used in the paper:

```bash
hf download da-eun07/rest2art --repo-type dataset --local-dir data/rest2art
# data/rest2art/{abo,hssd}-data/<object>/render/rest   multi-view rest-state renders
# data/rest2art/videos/<object>/*.mp4                  videos used for the paper tables
```

Run the full pipeline (2DGS mesh, part graph, video generation, tracking, joints, URDF) on one object:

```bash
python -m rest2art.main --source data/rest2art/abo-data/armoire_B07GFDZVYY/render/rest \
    --out outputs/armoire_B07GFDZVYY --env .env
```

The URDF and part meshes are written to `--out`. Each stage caches its result there, so a rerun
only recomputes what changed.

## Evaluation

To reproduce the joint-estimation results on ACD, see [`eval/`](eval/README.md). It runs on the
released videos, so the Wan2.2 weights and a large GPU are not needed.

## Citation

```bibtex
@inproceedings{lee2026rest2art,
  title={Articulated Object Reconstruction from Rest-State Observation},
  author={Lee, Daeun and Lee, Jaeah and Kim, Woosung and Jung, Haebeom and Park, Jaesik},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```
