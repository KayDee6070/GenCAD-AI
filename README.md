# GenCAD Fusion: Vision–Language CAD Sketch Completion (Weeks 6 → 11)

This project implements a **complete pipeline** for **CAD sketch completion** from **incomplete sketches** using **SketchGraphs** data. The core idea is to represent each CAD sketch in **two aligned modalities**:

- **Text modality:** a compact token sequence for primitives + quantized geometry (and reserved space for constraints).
- **Vision modality:** a rasterized 224×224 sketch image.

we build a **CADVLM‑style late‑fusion model** that aligns a pretrained **vision model (ViT‑MAE)** and a pretrained **language model (CodeT5)** using **Image‑Text Contrastive (ITC)** + **Language Modeling (LM)** + **Image Decoding** losses, while **freezing both encoders** and fine‑tuning only the fusion heads/decoders.



## Kaggle datasets used (add these to your notebook)

These three Kaggle datasets contain the data + pretrained checkpoints used by the notebook:

- **Main pipeline artifacts + fusion checkpoints:**  
  [`gencad-fusion`](https://www.kaggle.com/datasets/gopalpatil9/gencad-fusion)

- **Pretrained / fine‑tuned ViT‑MAE checkpoint:**  
  [`vit-mae-maksed-model`](https://www.kaggle.com/datasets/viprax17/vit-mae-maksed-model)

- **Pretrained / fine‑tuned CodeT5 checkpoint:**  
  [`open-source-code-t5`](https://www.kaggle.com/datasets/gopalpatil9/open-source-code-t5)

> If your SketchGraphs `.npy` files are stored in a different Kaggle dataset than the default paths in the notebook, just update `DataConfig.train_path / val_path / test_path`.

---

## Project structure

The notebook `gencad-fusion-final-2-....ipynb` is organized using markdown headings and includes:

1. **Load + filter SketchGraphs flat arrays**  
2. **Canonicalize geometry** (center + longest‑axis normalization)  
3. **Quantize** to `NUM_BINS` bins  
4. **Rasterize** with OpenCV (stable, non‑stretched renders)  
5. **Build dataset** returning `(tokens, masks, images)`  
6. **Load pretrained models** (CodeT5 + ViT‑MAE)  
7. **Week 11 late fusion** (ITC + LM + IMG losses)  
8. **Evaluation** with CADVLM‑style metrics + qualitative plots  
9. **Checkpoint saving** (best‑val loss + best CAD‑F1)

---

## How to use the pipeline (Kaggle)

### Step 1 — Create a Kaggle notebook
1. Create a new Kaggle Notebook (GPU recommended).
2. Add these datasets to the notebook **via “Add data”**:
   - `gopalpatil9/gencad-fusion`
   - `viprax17/vit-mae-maksed-model`
   - `gopalpatil9/open-source-code-t5`
   - (and the dataset containing `sg_t16_train.npy/sg_t16_validation.npy/sg_t16_test.npy` if separate)

### Step 2 — Install dependencies
Run this in the first notebook cell:
```bash
pip install -q git+https://github.com/PrincetonLIPS/SketchGraphs.git
pip install -q lz4 transformers opencv-python matplotlib pandas
```

### Step 3 — Fix dataset paths (one place only)
In the notebook config cell (`@dataclass DataConfig`), set:
- `train_path`, `val_path`, `test_path`
- checkpoint paths if you changed dataset names

Example checkpoint paths used in the notebook:
```python
"/kaggle/input/datasets/viprax17/vit-mae-maksed-model/vit_mae_best.pth"
"/kaggle/input/datasets/gopalpatil9/open-source-code-t5/week10_BEST_MODEL.pt"
"/kaggle/input/gencad-fusion/week11_fusion_best_valtotal.pt"
"/kaggle/input/gencad-fusion/week11_fusion_best_cadf1.pt"
"/kaggle/input/gencad-fusion/week11_fusion_last.pt"
```

### Step 4 — Run cells in order
Run the notebook top‑to‑bottom. The training loop will:
- train the fusion heads/decoders (encoders frozen)
- evaluate each epoch on fixed validation settings
- save the **best** checkpoints into `CONFIG.data.output_dir`

---

## How the fusion works

Fusion is done **after encoding** and **before decoding**:

### Encoders are frozen
- **Vision encoder (ViT‑MAE encoder):** frozen
- **Language encoder (CodeT5 encoder):** frozen

### Losses used (combined)
1. **ITC loss:** aligns pooled image + text embeddings in a shared space  
2. **LM loss:** conditions CodeT5 generation on vision via a trainable “vision → prefix tokens” bridge  
3. **Image decoding loss:** conditions MAE decoding on text via a trainable “text → latent injection” bridge

---

## Metrics

The evaluation function reports CADVLM‑style metrics on **generated** completions:

- **Sketch Accuracy (Ske‑Acc)**  
- **Entity Accuracy (Ent‑Acc)**  
- **CAD‑F1**

Validation uses **fixed randomness**:
- fixed truncation keep ratio (e.g., `VAL_KEEP = 0.5`)
- fixed MAE mask ratio (e.g., `val_masking_ratio = 0.50`)

Training uses randomness:
- truncation keep ratio sampled (e.g., 20%–70%)
- MAE mask ratio sampled (e.g., 30%–75%)

## Acknowledgements
- SketchGraphs dataset + tooling (`PrincetonLIPS/SketchGraphs`)
- HuggingFace Transformers (CodeT5, ViT‑MAE)
- Course: *Generative Modeling With CAD* (Weeks 6/9/10/11), Bauhaus‑Universität Weimar
