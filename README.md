# ECE1512 student project: image restoration and compression

This folder contains two connected notebook modules. The JPEG restoration experiment evaluates how much a decoder-side CNN improves a compressed image. The learned-compression experiment studies the encoder, quantizer, entropy coder, and decoder that determine the stored representation.

## Folder layout

| Path | Purpose |
|---|---|
| `jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb` | Training and evaluation for the restoration baseline in Section III |
| `dnn_compression_notebook/DNN_Compression_Student.ipynb` | Learned-compression notebook |
| `data_1um_bicubic/{train,val,test}/` | Supplied ADPPatches image splits |
| `jpeg_restoration_notebook/runs/` | Restoration checkpoints, training history, figures, and test tables |
| `requirements.txt` | Shared Python and Jupyter dependencies |

## Setup

Start in the directory containing this README and `requirements.txt`. The restoration run used Python 3.12, PyTorch 2.11.0 with CUDA 12.8, and an NVIDIA GeForce RTX 5060 Laptop GPU. The notebook selects CUDA when available and otherwise runs on CPU.

Create an environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run:

```sh
python -m pip install -r requirements.txt
python -m jupyter lab
```

## Module 1 — JPEG restoration baseline

### 1. Prepare the data

Use the course ADPPatches release. If the split folders are missing, extract the supplied `data_1um_bicubic.zip` beside this README. Check that `data_1um_bicubic/train/`, `val/`, and `test/` contain 12,616, 1,576, and 1,576 PNG patches, respectively. Keep the supplied assignments. Each source patch is 272 × 272 pixels.

### 2. Run the notebook

In JupyterLab, open `jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb` with the environment above. In **Configuration**, keep `MODE = "full"` and choose one of the following runs. Then restart the kernel and run all cells in order, including the correctness checks before training.

| Goal | Configuration |
|---|---|
| Recompute the report tables and figures using the saved model | Set `TRAIN_MODELS = False` and `OUTPUT_ROOT = Path("runs")`. The notebook reads both `runs/spatial_only/best.pt` and `history.json` in the same directory. If using `jpeg_restoration_full_results.zip`, extract its contents into `jpeg_restoration_notebook/runs/` first. |
| Train and evaluate from scratch | Set `TRAIN_MODELS = True`. Use `OUTPUT_ROOT = Path("runs_retrain")` to keep the supplied checkpoint and results available for comparison. The notebook creates this directory. |

Paths in the configuration are relative to `jpeg_restoration_notebook/`. If the data are stored elsewhere, set `DATA_ROOT` to the directory directly containing the three split folders.

### 3. Match the reported protocol

- **Image pairs.** The loader converts each patch to RGB. During training it samples a random 256 × 256 crop, applies horizontal and vertical flips independently with probability 0.5, and draws a JPEG quality uniformly from 10, 20, 30, 40, and 50. Pillow encodes the crop with 4:4:4 sampling (`subsampling=0`, `optimize=False`). The decoded crop is the input and the clean crop is the target, both scaled to [0, 1].
- **Training and selection.** The five-layer residual CNN has 32 hidden channels and 29,507 trainable parameters. Train for three epochs with spatial L1 loss, AdamW (initial learning rate 0.0002, weight decay 0.0001), cosine annealing, batch size 16, seed 42, and zero data-loader workers. Validation uses fixed centre crops and cycles through the five training qualities in sorted file order. The checkpoint with the highest mean validation PSNR was epoch 3 in the reported run (31.4474 dB).
- **Testing and bitrate.** Evaluate the same 1,576 centre crops at each of seven qualities: 10, 15, 20, 25, 30, 40, and 50. Qualities 15 and 25 are held out during training. At each quality, compare both the decoded JPEG and the restored RGB image with the same clean crop using the notebook's PSNR and SSIM functions. Both methods use the same JPEG file. Its bitrate is `8 × encoded file bytes / (256 × 256)`, including headers.

### 4. Check the outputs

Under the selected output root, `results/metrics_long.csv` should contain 14 rows of measurements (two methods at seven qualities), with 1,576 images per row. The following rounded values come from the saved run.

| Q | JPEG bpp | JPEG PSNR (dB) | CNN PSNR (dB) | JPEG SSIM | CNN SSIM |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.6002 | 26.37 | 28.24 | 0.7718 | 0.8293 |
| 25 | 1.0040 | 29.64 | 31.60 | 0.8557 | 0.8986 |
| 50 | 1.5075 | 31.84 | 33.35 | 0.8986 | 0.9244 |

The full comparison is in `results/metrics_table.csv` and the paired gains are in `results/gains_over_jpeg.csv`. The same directory holds the training curves, quality curves, and comparison images. To inspect all three report examples, set the qualitative cell's index loop to `[0, 1, 2]` (069, BY73, and BC38_R04) and the quality loop to `[10, 50]`, then rerun that cell after evaluation.

## Module 2 — Learned-compression experiments
