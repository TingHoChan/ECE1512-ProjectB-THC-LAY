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


### 1. Prepare the data

Use the same ADPPatches dataset and the supplied training, validation, and test splits as in Module 1. Set `DATA_ROOT` to the directory containing the `train/`, `val/`, and `test/` folders.

For the learned-compression experiments, RGB images are cropped to 64 × 64 pixels. The reported experiments use 1,024 training samples, 128 validation samples, and 256 fixed held-out test samples.

### 2. Run the notebook

In JupyterLab, run `dnn_compression_notebook/DNN_Compression_Student.ipynb' using the environment described above. In the configuration cell, set `MODE = "larger"` and use the reference configuration shown below. Restart the kernel and execute the cells in order, including the correctness checks before training.

| **Parameter** | **Configuration** |
|---|---|
| Random seed | 1512 |
| Crop size | 64 × 64 |
| Batch size | 32 |
| Training samples | 1024 |
| Validation samples | 128 |
| Model width | 64 |
| Latent dimension | 16 |
| Downsampling levels | 1 |
| Codebook size | 256 |
| Straight-through estimation | True |
| Warm-start epochs | 8 |
| Training epochs | 40 |
| Learning rate | 0.0002 |
| Rate multiplier | 0.0001 |

To reproduce the reported test results, use the fixed held-out test loader containing 256 samples selected using `all_test_paths[128:384]`. Use this same loader for the reference configuration, JPEG comparison, and all ablation experiments.

Two evaluation options are available:

- **Evaluate the saved reference model:** Load `best.pt` from `runs/solution_larger_20261208_182954_494586/` using the notebook's `load_checkpoint()` function. Run the evaluation and JPEG comparison cells using the fixed test loader.
- **Train from scratch:** Run the warm-start initialization and training cells using the reference configuration. The notebook creates a new run directory containing the trained checkpoints and training history.

### 3. Match the reported protocol

- **Model architecture.** The simplified RDVQ model uses a convolutional encoder and decoder, a trainable codebook, and a learned categorical prior. The reference encoder transforms a 64 × 64 RGB image into a 32 × 32 × 16 latent representation. Each latent vector is represented by one of the 256 codebook entries.
- **Training and selection.** Perform eight epochs of warm-start initialization, followed by 40 epochs of joint rate–distortion optimization using Adam with a learning rate of 0.0002. The training objective combines MSE reconstruction loss and estimated bitrate with a rate multiplier of 0.0001. Straight-through estimation is enabled, and the temperature decreases geometrically during training. The reported reference run uses an initial temperature of approximately 0.03002 and a final temperature of 0.00600. Select the checkpoint with the lowest validation rate–distortion loss under hard quantization.
- **Testing.** Evaluate the trained model on the 256 fixed test images using hard quantization, actual bitstream compression, and decompression. Calculate PSNR and SSIM by comparing each reconstructed image with its original image.
- **JPEG comparison.** Compress the same test images using JPEG at quality settings 1, 10, 20, 30, 50, 70, and 90, with 4:4:4 chroma sampling (`subsampling=0`). Use the same PSNR and SSIM functions for both methods.
- **Bitrate calculation.** Report three bitrate measurements for the DNN-based method:
  - Estimated BPP: coding cost predicted by the learned categorical prior.
  - Payload BPP: actual size of the compressed codebook indices divided by the number of image pixels.
  - Full BPP: actual size of the complete bitstream, including its header information, divided by the number of image pixels.

Both actual bitrate measurements are converted from bytes to bits. The JPEG bitrate is calculated using the complete encoded file size. The trained model weights are excluded from the bitrate calculation because the same model is assumed to be available at both the sender and receiver.

### 4. Reproduce the ablation experiments

Three parameters are investigated: codebook size, rate multiplier, and latent dimension. Each configuration is trained independently using the same dataset splits, random seed, warm-start procedure, and training budget.

| **Experiment** | **Reference value** | **Additional values** |
|---|---:|---|
| Codebook size | 256 | 64, 128 |
| Rate multiplier | 0.0001 | 0.001, 0.01 |
| Latent dimension | 16 | 4, 8 |

Run the corresponding ablation cells in the notebook. For the rate multiplier experiment, the saved checkpoints from the optional rate multiplier sweep can be reused without retraining.

Evaluate all seven configurations using the same fixed test loader. Use full bitstream BPP for the rate–distortion plots.

The temperature schedules are kept as consistent as possible. Minor differences exist in the codebook size and rate multiplier experiments due to warm-start initialization. The latent dimension experiments use the same temperature schedule as the reference configuration.

### 5. Check the outputs

The `jpeg_comparison/` directory under each run contains the per-image results, summary statistics, rate–distortion plots, compressed bitstreams, and reconstruction examples.

The following rounded values are obtained from the saved reference run.

| **Method** | **Full BPP** | **PSNR (dB)** | **SSIM** |
|---|---:|---:|---:|
| JPEG Q10 | 1.755 | 26.79 | 0.765 |
| JPEG Q30 | 2.283 | 30.86 | 0.864 |
| JPEG Q50 | 2.679 | 32.46 | 0.895 |
| DNN (Reference) | 1.544 | 31.71 | 0.912 |

The reference model achieves a payload bitrate of 1.281 BPP and an estimated bitrate of 1.942 BPP. Among the 256 codebook entries, 215 are used over the test dataset.

The following table summarizes the reported ablation results.

| **Configuration** | **Estimated BPP** | **Full BPP** | **PSNR (dB)** | **SSIM** | **Utilization (%)** |
|---|---:|---:|---:|---:|---:|
| Reference | 1.942 | 1.544 | 31.71 | 0.912 | 84.0 |
| Codebook size = 64 | 1.449 | 1.461 | 30.57 | 0.901 | 96.9 |
| Codebook size = 128 | 1.693 | 1.730 | 31.23 | 0.905 | 89.1 |
| Rate multiplier = 0.001 | 1.920 | 1.460 | 31.49 | 0.911 | 80.9 |
| Rate multiplier = 0.01 | 1.856 | 1.216 | 30.60 | 0.903 | 59.0 |
| Latent dimension = 4 | 1.950 | 1.522 | 31.48 | 0.909 | 88.3 |
| Latent dimension = 8 | 1.942 | 1.520 | 31.39 | 0.908 | 85.2 |

The detailed evaluation results are saved in `per_image.csv` and `summary.json` inside each configuration's `jpeg_comparison/` directory. The aggregated ablation results are saved in the reference run directory:

- `ablation_codebook_results.csv`
- `ablation_rate_results.csv`
- `ablation_latent_results.csv`

Run the final plotting cells to reproduce the combined BPP–PSNR and BPP–SSIM scatter plots and the six reconstruction examples. Set `image_idx = 0` to reproduce the qualitative comparison shown in the report.

Small numerical differences may occur when retraining due to differences in hardware, software versions, and GPU computation.
