# SegFormer vs. CNN U-Net for Building Damage Segmentation on xBD

**ECS 174: Computer Vision | University of California, Davis | December 2026**

Charitha Dendhi · Parnita Chowtoori · Pranav Kapoor

Five-class, pixel-level building damage segmentation on the [xBD](https://arxiv.org/abs/1911.09296) satellite dataset. We fine-tune a pretrained transformer-based **SegFormer** and train a **CNN U-Net** from scratch, then compare them on 933 held-out image pairs.

> **Main question:** does higher overall pixel accuracy mean better recognition of damaged buildings?
> **Short answer:** no. The U-Net has the higher pixel accuracy, but SegFormer is better on mean IoU, mean Dice, and the two hardest damage classes.

---

## Task

Each example is an aligned **pre-disaster** RGB image and **post-disaster** RGB image with building polygons and damage labels. Every pixel is classified into one of five classes:

| ID | Class |
|----|-------|
| 0 | Background |
| 1 | No damage |
| 2 | Minor damage |
| 3 | Major damage |
| 4 | Destroyed |

## Approach

- **Input:** both dates are resized to 512 × 512, normalized with ImageNet statistics, and stacked into one **six-channel** tensor. Post-disaster polygons are rasterized into the mask.
- **SegFormer:** hierarchical transformer encoder with a lightweight decoder (Hugging Face Transformers). The first patch projection is expanded from 3 to 6 channels (early fusion). Class-weighted cross-entropy, AdamW, initial LR 6e-5, 14 epochs.
- **CNN U-Net:** custom four-stage encoder, skip-connected decoder, GroupNorm/ReLU blocks, five-class head. Plain cross-entropy, AdamW, initial LR 3e-4, 15 epochs (best validation checkpoint: epoch 14).
- **Pilot study:** a 600-pair, five-epoch pilot compared a ResNet34 U-Net, early-fusion SegFormer-B0, and a Siamese SegFormer-B0 (shared encoder, absolute feature difference). The pilot informed the dataset handling and training-time estimates; the final models are the ones described above.
- **Data split:** 2,799 `tier1` training pairs, 933 `hold` validation pairs, and a separate 933-pair labeled test set used only for final evaluation.

## Results

Final evaluation on all 933 held-out test pairs (means include background):

| Model | Pixel acc. | Mean IoU | Mean Dice |
|-------|-----------:|---------:|----------:|
| SegFormer | 95.40% | **45.49%** | **58.00%** |
| CNN U-Net | **97.24%** | 44.01% | 53.86% |

Per-class overlap (%):

| Class | SegFormer IoU | U-Net IoU | SegFormer Dice | U-Net Dice |
|-------|--------------:|----------:|---------------:|-----------:|
| Background | 95.99 | **97.83** | 97.95 | **98.90** |
| No damage | 54.08 | **59.56** | 70.20 | **74.66** |
| Minor damage | **17.49** | 1.56 | **29.77** | 3.07 |
| Major damage | **27.57** | 23.37 | **43.23** | 37.89 |
| Destroyed | 32.33 | **37.70** | 48.86 | **54.76** |

Excluding background, SegFormer scores 32.87% mean IoU / 48.01% mean Dice versus 30.55% / 42.59% for the U-Net.

### Key findings

- **Accuracy is misleading here.** Background is 94.47% of labeled test pixels, so a model can score high accuracy while handling buildings poorly.
- **Minor damage is the hardest class.** SegFormer recovers 48.1% of minor-damage pixels (confusing 24.7% with major and 17.2% with no damage). The U-Net labels only 1.6% of them as minor, sending 50.6% to no damage and 31.0% to background.
- **The U-Net is stronger on the easy and extreme classes** (background, no damage, destroyed).
- Distinguishing subtle roof changes remains the weakest part of both systems.

## Repository contents

| File | Purpose |
|------|---------|
| `xBD_Full_Training_SegFormer_vs_CNN.ipynb` | Data pipeline, six-channel SegFormer fine-tuning, U-Net training, validation metrics, and training curves |
| `xBD_Final_Test_Evaluation_Batched.ipynb` | Loads the best checkpoints and evaluates both models on the held-out test set; writes metric CSV/JSON files |
| `ECS174_Final_Project_Report.pdf` | Full project report with figures and error analysis |

## How to run

Both notebooks were written for **Google Colab with a GPU runtime**.

1. **Get the data.** Download xBD from the [official site](https://xview2.org/dataset). The notebooks expect the GeoTIFF release as a single `.tgz` archive plus a manifest CSV.
2. **Set up Google Drive.** Upload the archive and manifest to a Drive folder, then update the path constants at the top of each notebook (they currently point to our shared drive, `ECS174_otherfiles`):
   - `DRIVE_PROJECT`
   - `ARCHIVE_PATH`
   - `MANIFEST_PATH`
   - `CHECKPOINT_DIR`
3. **Train.** Open `xBD_Full_Training_SegFormer_vs_CNN.ipynb`, mount Drive, install the dependencies in the first cells, and run top to bottom. The archive stays compressed; a gzip seek index (`indexed_gzip`) is built once and individual TIFF/JSON members are extracted per chunk. Checkpoints and histories are saved to Drive, so training can resume after a Colab disconnect.
4. **Evaluate.** Open `xBD_Final_Test_Evaluation_Batched.ipynb` and run it after training. It reuses the best checkpoints and saves the final metrics and per-class results.

**Main dependencies:** PyTorch, Hugging Face Transformers, `rasterio`, `shapely`, `indexed_gzip`, `numpy`, `pandas`, `Pillow`, `tqdm`, `matplotlib`. The pilot also used `segmentation-models-pytorch`.

**Not included in this repo:** the xBD dataset and model checkpoints (too large; see above to obtain the data).

## Limitations

- The two models use **different loss functions and learning rates**, so the comparison does not isolate the effect of architecture.
- SegFormer's loss has a discontinuity around epochs 5–6 (consistent with a change in the training objective that was not logged), so its loss is not directly comparable across that point or against the U-Net.
- Results do not establish performance on entirely unseen disaster types.
- Metrics are pixel-level, not object-level detection rates.

## Future work

- Compare class-balanced objectives under matched training conditions.
- Inspect predicted masks against building outlines.
- Report results separately by disaster type.

## Team contributions

- **Charitha Dendhi:** testing script, CNN training (with Pranav), data preprocessing and merging.
- **Parnita Chowtoori:** pilot pipeline design, cloud-storage-to-Colab data pipeline, SegFormer training.
- **Pranav Kapoor:** CSIF setup for CNN training, running all model evaluations, major contributor to the report and slides.

## AI and external code disclosure

ChatGPT was used to help adapt evaluation code for local execution, check result summaries, write graph-generation code, and edit the report and slides. All training, checkpoint selection, and test inference were run in our own compute environment, and the reported numbers come from saved machine-generated outputs. We use PyTorch and Hugging Face Transformers and did not reimplement these libraries.

## References

1. R. Gupta et al., "xBD: A Dataset for Assessing Building Damage from Satellite Imagery," arXiv:1911.09296, 2019.
2. R. Gupta and M. Shah, "RescueNet: Joint Building Segmentation and Damage Assessment from Satellite Imagery," ICPR, 2021.
3. H. Hao et al., "An Attention-Based System for Damage Assessment Using Satellite Imagery," IGARSS, 2021.
4. I. Alisjahbana et al., "DeepDamageNet: A Two-Step Deep-Learning Model for Multi-Disaster Building Damage Segmentation and Classification Using Satellite Imagery," arXiv:2405.04800, 2024.
5. E. Xie et al., "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers," NeurIPS, 2021.
6. O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI, 2015.
