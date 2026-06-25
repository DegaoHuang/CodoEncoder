
```
# CodonEncoder

**CodonEncoder** is a deep learning framework that learns a dense, biologically meaningful 64‑dimensional embedding space for all 61 sense codons.  
The model leverages contrastive learning, physicochemical property prediction, and PCA alignment to produce codon representations that reflect both amino‑acid chemistry and evolutionary substitution patterns (e.g., BLOSUM62).

---

## Key Features

- **Codon‑level & Amino‑acid‑level evaluation** – KNN accuracy is measured using **leave‑one‑out** (LOO) to avoid overfitting; other metrics (PAS, EAS, Avg_R) are computed globally.
- **Physicochemical alignment** – Uses 9 selected AAIndex properties (hydrophobicity, polarity, volume, etc.) to guide the embedding space.
- **Evolutionary benchmarking** – Compares learned similarities against the BLOSUM62 substitution matrix.
- **Comprehensive visualisation** – Produces **21 publication‑ready SVG plots**, including t‑SNE, confusion matrices, mutation landscapes, and substitution networks.
- **Ablation & comparison studies** – Automatically runs ablation variants (No PCA, No Contrastive, No Outer‑product) and compares against one‑hot, BLOSUM62, and random embeddings.

---

## Installation

### 1. Clone or download the repository

Place the following files in the same directory:

- `codon_encoder.py` (the main script)
- `environment.yml` (Conda environment definition)

### 2. Set up the Conda environment

We recommend using the provided Conda environment to ensure all dependencies are correctly versioned.

```bash
conda env create -f environment.yml
```

This creates an environment named `codon_env`. Activate it with:

```bash
conda activate codon_env
```

### 3. Optional dependencies

- The script uses **`aaindex`** to fetch official AAIndex properties – this is installed via `pip` in the environment.
- The **`scoring-matrices`** package is *optional*. If not installed, the script automatically falls back to a manually defined BLOSUM62 matrix. To install it (recommended for full fidelity):

```bash
pip install scoring-matrices
```

---

## How to Use & Tune Parameters

### 1. Run the default pipeline
Make sure your Conda environment (`codon_env`) is activated, then simply run:

```bash
python codon_encoder.py
```

This will execute the entire pipeline with the pre‑tuned optimal hyperparameters (300 epochs for final training + 100 epochs for ablation).

---

### 2. Adjusting Parameters (Hyperparameter Tuning)

Since the script does **not** use command-line arguments (argparse) by default, you need to edit the Python file directly to change the settings.

Open `codon_encoder.py` in any text editor and scroll to the top **Configuration** section (around line 30). You will see these variables:

```python
# ==================== Configuration ====================
FINAL_TRAIN_EPOCHS = 300      # Main training epochs
ABLATION_EPOCHS = 100         # Ablation study epochs
BATCH_SIZE = 384              # Batch size (reduce if GPU OOM)
SEED = 42                     # Random seed for reproducibility

BEST_PARAMS = {
    'lr': 5e-5,               # Learning rate
    'temp': 0.2,              # Contrastive temperature
    'lambda_pca': 0.10,       # PCA alignment loss weight
    'lambda_reg': 0.8,        # Physicochemical regression loss weight
    'dropout_rate': 0.05      # Dropout rate in MLP layers
}
```

#### What each parameter controls:

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `FINAL_TRAIN_EPOCHS` | 300 | More epochs = better convergence, but longer runtime. |
| `ABLATION_EPOCHS` | 100 | Epochs for the ablation study (shorter to save time). |
| `BATCH_SIZE` | 384 | Reduce to 128 or 64 if you run out of GPU memory. |
| `lr` | 5e-5 | Learning rate. Increase for faster training, decrease for finer adjustments. |
| `temp` | 0.2 | Contrastive temperature. Lower values push negatives further apart. |
| `lambda_pca` | 0.10 | Weight for aligning PC1-3 with physicochemical properties. Set to `0.0` to disable. |
| `lambda_reg` | 0.8 | Weight for predicting AAIndex values. Set to `0.0` to disable. |
| `dropout_rate` | 0.05 | Adds regularization. Increase to 0.1–0.2 if you notice overfitting. |

#### Example: quick test run
If you want to test the script quickly without waiting for 300 epochs, change:
```python
FINAL_TRAIN_EPOCHS = 10
ABLATION_EPOCHS = 5
```
Then save and run `python codon_encoder.py`.

---

### 3. (Optional) Add command-line arguments yourself

If you prefer passing parameters via the terminal, you can easily extend the script by adding `argparse`. At the bottom of the script, replace the `main()` call with:

```python
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=384)
    args = parser.parse_args()
    
    # Override globals
    BEST_PARAMS['lr'] = args.lr
    FINAL_TRAIN_EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    main()
```
Then you can run:
```bash
python codon_encoder.py --lr 1e-4 --epochs 100 --batch_size 128
```

---

## Outputs

After successful execution, the following files are created in the current working directory:

| File / Folder | Description |
| :--- | :--- |
| `codon_encoder_best.pth` | Best model weights (PyTorch state dict). |
| `codon_embeddings.npy` | Final 64‑D codon embeddings (NumPy array). |
| `codon_embeddings.csv` | Same embeddings, in CSV format. |
| `*.svg` | 21 vector‑graphics plots (loss curve, t‑SNE, benchmark, correlation matrices, mutation landscape, substitution networks, etc.). |
| `mutation_distance_ranking.csv` | Ranked list of amino‑acid pair mutation distances (model vs BLOSUM). |
| `prediction_vs_true.csv` | Table comparing predicted vs true physicochemical properties (averaged over 5 repeats). |
| `comparison_results.csv` | Metric summary for one‑hot, BLOSUM62, random, and our model. |
| `ablation_results/` | Folder containing ablation summary CSV and the ablation study bar chart. |

---

## Evaluation Metrics Explained

| Metric | Level | Method |
| :--- | :--- | :--- |
| **KNN** | Codon / AA | **Leave‑One‑Out** (LOO) to prevent data leakage. |
| **PAS** (Physicochemical Alignment Score) | AA | Pearson correlation between pairwise cosine distances in the embedding space and pairwise cosine distances in the physicochemical property space. |
| **EAS** (Evolutionary Alignment Score) | AA | Pearson correlation between pairwise cosine similarities in the embedding space and BLOSUM62 similarities. |
| **Avg_R** | Codon / AA | Average Pearson correlation between predicted and true physicochemical properties (linear regression from embeddings). |
| **Intra/Inter Ratio** | Codon | Ratio of average distances within the same amino‑acid group vs. different groups. Lower is better for clustering. |
| **PC1‑Hydrophobicity** | Codon | Spearman correlation between the first principal component of the embeddings and the true hydrophobicity values. |

---

## Troubleshooting

| Issue | Solution |
| :--- | :--- |
| `ImportError: aaindex` | Ensure the environment is activated and `aaindex` is installed (`pip install aaindex`). |
| `CUDA out of memory` | Reduce `BATCH_SIZE` (default 384) to a lower value (e.g., 128). |
| Plots look empty or missing fonts | Ensure `matplotlib` and `networkx` are correctly installed. If using a headless server, you may need to set the backend: `import matplotlib; matplotlib.use('Agg')` (already handled by the script). |
| Ablation or comparison results are not generated | Check that `codon_encoder_best.pth` exists after the final training – the comparison experiment loads this file. |

---

## Citation / References

If you use this code in your research, please acknowledge the following resources:

- AAIndex: Kawashima et al. (2008) – *Nucleic Acids Research*.
- BLOSUM62: Henikoff & Henikoff (1992) – *PNAS*.
- This implementation: Contrastive learning architecture inspired by SimCLR, adapted for biological sequences.

---

## License

This project is provided for academic and research purposes. Please refer to the original package licenses for third‑party dependencies.

---

**Enjoy exploring the codon embedding landscape!**  
For questions or issues, please open an issue in your repository or contact the maintainer.
```
