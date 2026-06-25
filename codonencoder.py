#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CodonEncoder – A deep learning model for codon embedding learning.
This script trains an encoder that maps codons to a 64‑dimensional space,
aligning physicochemical properties and evolutionary substitution patterns.
All evaluations: KNN uses leave‑one‑out (LOO); other metrics are global.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, pairwise_distances, confusion_matrix
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr, spearmanr, chi2
from scipy.interpolate import griddata
from sklearn.manifold import MDS
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from tqdm import tqdm
import warnings
import os
import json
import random

warnings.filterwarnings('ignore')

# ==================== Configuration ====================
FINAL_TRAIN_EPOCHS = 300
ABLATION_EPOCHS = 100
BATCH_SIZE = 384
SEED = 42

BEST_PARAMS = {
    'lr': 5e-5,
    'temp': 0.2,
    'lambda_pca': 0.10,
    'lambda_reg': 0.8,
    'dropout_rate': 0.05
}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ==================== Basic Data ====================
BASE_TO_ID = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'U': 3}

codon_to_aa = {
    'GCU':'Ala','GCC':'Ala','GCA':'Ala','GCG':'Ala',
    'CGU':'Arg','CGC':'Arg','CGA':'Arg','CGG':'Arg','AGA':'Arg','AGG':'Arg',
    'AAU':'Asn','AAC':'Asn',
    'GAU':'Asp','GAC':'Asp',
    'UGU':'Cys','UGC':'Cys',
    'CAA':'Gln','CAG':'Gln',
    'GAA':'Glu','GAG':'Glu',
    'GGU':'Gly','GGC':'Gly','GGA':'Gly','GGG':'Gly',
    'CAU':'His','CAC':'His',
    'AUU':'Ile','AUC':'Ile','AUA':'Ile',
    'UUA':'Leu','UUG':'Leu','CUU':'Leu','CUC':'Leu','CUA':'Leu','CUG':'Leu',
    'AAA':'Lys','AAG':'Lys',
    'AUG':'Met',
    'UUU':'Phe','UUC':'Phe',
    'CCU':'Pro','CCC':'Pro','CCA':'Pro','CCG':'Pro',
    'UCU':'Ser','UCC':'Ser','UCA':'Ser','UCG':'Ser','AGU':'Ser','AGC':'Ser',
    'ACU':'Thr','ACC':'Thr','ACA':'Thr','ACG':'Thr',
    'UGG':'Trp',
    'UAU':'Tyr','UAC':'Tyr',
    'GUU':'Val','GUC':'Val','GUA':'Val','GUG':'Val',
}
aa_list = sorted(set(codon_to_aa.values()))
aa_to_id = {aa: i for i, aa in enumerate(aa_list)}
codon_to_group = {codon: aa_to_id[aa] for codon, aa in codon_to_aa.items()}

aa3_to_1 = {
    'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C',
    'Gln':'Q','Glu':'E','Gly':'G','His':'H','Ile':'I',
    'Leu':'L','Lys':'K','Met':'M','Phe':'F','Pro':'P',
    'Ser':'S','Thr':'T','Trp':'W','Tyr':'Y','Val':'V'
}
all_aa1 = ['A','R','N','D','C','Q','E','G','H','I','L','K','M','F','P','S','T','W','Y','V']

def load_aaindex_properties():
    """Load 9 selected AAIndex properties and normalise them to [0,1]."""
    selected_indices = [
        'KYTJ820101', 'GRAR740102', 'GRAR740103', 'ZIMJ680104',
        'CHOC760101', 'NAGK730101', 'LEVM780102', 'MCMT640101', 'BHAR880101'
    ]
    aa_order = 'ARNDCQEGHILKMFPSTWYV'
    try:
        from aaindex import aaindex1
        print("✅ Using aaindex1 to load official AAIndex data")
    except ImportError:
        raise ImportError("❌ aaindex library not installed. Run: pip install aaindex")
    raw_data = {aa: [] for aa in aa_order}
    for idx in selected_indices:
        try:
            record = aaindex1[idx]
            val_dict = record.values if hasattr(record, 'values') else record
            values = [val_dict[aa] for aa in aa_order]
        except Exception as e:
            raise ValueError(f"❌ Failed to load index {idx}: {e}")
        v_min, v_max = min(values), max(values)
        norm_vals = [(v - v_min) / (v_max - v_min) for v in values] if v_max != v_min else [0.5]*20
        for i, aa in enumerate(aa_order):
            raw_data[aa].append(norm_vals[i])
    aa1_to_3 = {v: k for k, v in aa3_to_1.items()}
    result = {aa3: raw_data.get(aa1, [0.0]*len(selected_indices)) for aa1, aa3 in aa1_to_3.items()}
    return result

try:
    aa_props_raw = load_aaindex_properties()
except Exception as e:
    print(e)
    raise

aa_to_props = {aa: torch.tensor(vals, dtype=torch.float32) for aa, vals in aa_props_raw.items()}
codon_to_props = {codon: aa_to_props[aa] for codon, aa in codon_to_aa.items()}
prop_names = ['Hydrophobicity', 'Polarity', 'Volume', 'Charge(pI)',
              'ASA', 'Helix_tend', 'Sheet_tend', 'Refractivity', 'Flexibility']
print("✅ AAIndex data loaded")

# ==================== BLOSUM62 Matrix (manual fallback) ====================
def get_blosum62_manual():
    """Return a normalised BLOSUM62 matrix as a numpy array."""
    aa_list_blosum = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']
    blosum62_raw = [
        [ 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0],
        [-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3],
        [-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3],
        [-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3],
        [ 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
        [-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2],
        [-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2],
        [ 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3],
        [-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3],
        [-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3],
        [-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1],
        [-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2],
        [-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1],
        [-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1],
        [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2],
        [ 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2],
        [ 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0],
        [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3],
        [-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1],
        [ 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4],
    ]
    aa_to_idx = {aa: i for i, aa in enumerate(aa_list_blosum)}
    aa1_list = [aa3_to_1[aa] for aa in aa_list]
    blosum_ordered = np.zeros((20, 20))
    for i, aa_i in enumerate(aa1_list):
        for j, aa_j in enumerate(aa1_list):
            idx_i = aa_to_idx.get(aa_i, -1)
            idx_j = aa_to_idx.get(aa_j, -1)
            if idx_i >= 0 and idx_j >= 0:
                blosum_ordered[i, j] = blosum62_raw[idx_i][idx_j]
            else:
                blosum_ordered[i, j] = -4
    return blosum_ordered

blosum_sim_matrix = None
try:
    from scoring_matrices import ScoringMatrix
    blosum62 = ScoringMatrix.from_name("BLOSUM62")
    aa1_list = [aa3_to_1[aa] for aa in aa_list]
    blosum_raw = np.zeros((20,20))
    for i, aa1_i in enumerate(aa1_list):
        for j, aa1_j in enumerate(aa1_list):
            try:
                blosum_raw[i,j] = blosum62[aa1_i, aa1_j]
            except:
                blosum_raw[i,j] = blosum62[aa1_j, aa1_i]
    blosum_norm = (blosum_raw - blosum_raw.min()) / (blosum_raw.max() - blosum_raw.min() + 1e-8)
    blosum_sim_matrix = torch.tensor(blosum_norm, dtype=torch.float32, device=DEVICE)
    print("✅ BLOSUM62 similarity matrix loaded (from scoring_matrices)")
except:
    blosum_raw = get_blosum62_manual()
    blosum_norm = (blosum_raw - blosum_raw.min()) / (blosum_raw.max() - blosum_raw.min() + 1e-8)
    blosum_sim_matrix = torch.tensor(blosum_norm, dtype=torch.float32, device=DEVICE)
    print("✅ BLOSUM62 similarity matrix loaded (manual)")

# ==================== Colours ====================
COLORS = {
    'blue': '#1f77b4',
    'orange': '#ff7f0e',
    'green': '#2ca02c',
    'red': '#d62728',
    'purple': '#9467bd',
    'brown': '#8c564b',
    'pink': '#e377c2',
    'gray': '#7f7f7f',
    'cyan': '#17becf',
    'yellow': '#bcbd22',
}
CATEGORY_COLORS = {
    'Hydrophobic': COLORS['blue'],
    'Charged': COLORS['red'],
    'Polar': COLORS['green'],
    'Special': COLORS['orange'],
}
BAR_COLORS = [COLORS['blue'], COLORS['orange'], COLORS['green']]
HEATMAP_CMAP = 'viridis'
DIVERGING_CMAP = 'coolwarm'
ERROR_CMAP = 'Reds'

# ==================== Model ====================
class CodonEncoder(nn.Module):
    """Codon encoder with optional outer‑product interactions."""
    def __init__(self, base_dim=32, out_dim=64, use_outer=True, dropout_rate=0.0):
        super().__init__()
        self.use_outer = use_outer
        self.emb1 = nn.Embedding(4, base_dim)
        self.emb2 = nn.Embedding(4, base_dim)
        self.emb3 = nn.Embedding(4, base_dim)
        if self.use_outer:
            input_dim = base_dim*3 + base_dim*base_dim*2
        else:
            input_dim = base_dim*3
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, out_dim)
        )
        self.prop_head = nn.Linear(out_dim, 9)

    def forward(self, x):
        e1 = self.emb1(x[:, 0])
        e2 = self.emb2(x[:, 1])
        e3 = self.emb3(x[:, 2])
        if self.use_outer:
            o12 = torch.bmm(e1.unsqueeze(2), e2.unsqueeze(1)).flatten(start_dim=1)
            o23 = torch.bmm(e2.unsqueeze(2), e3.unsqueeze(1)).flatten(start_dim=1)
            feat = torch.cat([e1, e2, e3, o12, o23], dim=1)
        else:
            feat = torch.cat([e1, e2, e3], dim=1)
        emb = self.fc(feat)
        props_pred = self.prop_head(emb)
        return emb, props_pred

# ==================== Dataset ====================
class CodonDataset(Dataset):
    """Repeat each codon 50 times for training."""
    def __init__(self):
        self.codons = list(codon_to_group.keys()) * 50

    def __len__(self):
        return len(self.codons)

    def __getitem__(self, idx):
        codon_str = self.codons[idx]
        codon = torch.tensor([BASE_TO_ID[ch] for ch in codon_str], dtype=torch.long)
        group_id = codon_to_group[codon_str]
        props = codon_to_props[codon_str]
        return codon, group_id, props

# Instantiate the dataset globally (used by ablation and training)
dataset = CodonDataset()
print(f"📊 Dataset size: {len(dataset)} samples")

# ==================== Loss Functions ====================
def pca_alignment_loss(embeddings, props_true, n_components=3):
    """
    Align the first few principal components of embeddings with those of
    the physicochemical properties.
    """
    noise = torch.randn_like(embeddings) * 1e-6
    emb_centered = embeddings - embeddings.mean(dim=0, keepdim=True) + noise
    props_centered = props_true - props_true.mean(dim=0, keepdim=True)
    try:
        U_emb, S_emb, V_emb = torch.svd(emb_centered)
        U_prop, S_prop, V_prop = torch.svd(props_centered)
    except RuntimeError:
        return torch.tensor(1.0, device=embeddings.device)
    n_comp = min(n_components, U_emb.shape[1], U_prop.shape[1])
    pc_emb = U_emb[:, :n_comp]
    pc_prop = U_prop[:, :n_comp]
    corr_sum = 0.0
    for i in range(n_comp):
        emb_vec = pc_emb[:, i]
        prop_vec = pc_prop[:, i]
        emb_norm = F.normalize(emb_vec.unsqueeze(1), dim=0)
        prop_norm = F.normalize(prop_vec.unsqueeze(1), dim=0)
        corr = (emb_norm.T @ prop_norm).squeeze()
        corr_sum += corr.abs()
    return 1.0 - (corr_sum / n_comp)

def joint_loss(embeddings, props_pred, group_ids, props_true,
               temp=0.35, lambda_reg=0.5, lambda_pca=0.065):
    """
    Combined loss: contrastive + regression + PCA alignment.
    """
    emb_norm = F.normalize(embeddings, dim=1)
    sim = emb_norm @ emb_norm.T
    pos_mask = (group_ids.unsqueeze(1) == group_ids.unsqueeze(0)).float()
    pos_mask.fill_diagonal_(0)
    exp_sim = torch.exp(sim / temp)
    pos_sum = (exp_sim * pos_mask).sum(dim=1)
    neg_sum = exp_sim.sum(dim=1) - exp_sim.diag()
    loss_contrast = -torch.log(pos_sum / (neg_sum + 1e-8) + 1e-8).mean()
    loss_reg = F.mse_loss(props_pred, props_true)
    loss_pca = pca_alignment_loss(embeddings, props_true, n_components=3)
    return loss_contrast + lambda_reg * loss_reg + lambda_pca * loss_pca

# ==================== Evaluation (KNN with LOO, others global) ====================
def evaluate_full_mixed(model, device):
    """
    Evaluate the model:
      - Codon KNN : leave‑one‑out
      - AA KNN    : leave‑one‑out
      - PAS, EAS, Avg_R, etc. : global (computed on all points)
    Returns a dictionary of metrics and some embeddings.
    """
    model.eval()
    unique_codons = list(codon_to_group.keys())
    codon_tensors = torch.tensor([[BASE_TO_ID[ch] for ch in c] for c in unique_codons], dtype=torch.long).to(device)

    try:
        with torch.no_grad():
            embeddings, props_pred = model(codon_tensors)
            embeddings = embeddings.cpu().numpy()
            props_pred = props_pred.cpu().numpy()

        if np.isnan(embeddings).any() or np.isnan(props_pred).any():
            print("❌ Model output contains NaN")
            return None, None, None, None, None

        group_ids = np.array([codon_to_group[c] for c in unique_codons])
        aa_names = [codon_to_aa[c] for c in unique_codons]
        props_true = np.array([codon_to_props[c].numpy() for c in unique_codons])

        # ---- Codon-level KNN (LOO) ----
        knn = KNeighborsClassifier(n_neighbors=3)
        loo = LeaveOneOut()
        y_true, y_pred = [], []
        for train_idx, test_idx in loo.split(embeddings):
            knn.fit(embeddings[train_idx], group_ids[train_idx])
            y_pred.append(knn.predict(embeddings[test_idx])[0])
            y_true.append(group_ids[test_idx][0])
        codon_knn = accuracy_score(y_true, y_pred)

        # ---- Codon-level Avg_R (global) ----
        r_list = []
        for i in range(9):
            lr = LinearRegression()
            lr.fit(embeddings, props_true[:, i])
            pred = lr.predict(embeddings)
            r, _ = pearsonr(pred, props_true[:, i])
            r_list.append(r if not np.isnan(r) else 0.0)
        codon_avg_r = np.mean(r_list)
        codon_rmse = np.sqrt(np.mean((embeddings @ np.linalg.pinv(embeddings) @ props_true - props_true) ** 2))

        # ---- Intra/Inter Ratio (global) ----
        dist = pairwise_distances(embeddings)
        intra, inter = [], []
        for i in range(61):
            for j in range(i+1, 61):
                if group_ids[i] == group_ids[j]:
                    intra.append(dist[i, j])
                else:
                    inter.append(dist[i, j])
        intra_ratio = np.mean(intra) / (np.mean(inter) + 1e-8)

        # ---- PC1-Hydrophobicity (global) ----
        pca = PCA(n_components=1)
        pc1 = pca.fit_transform(embeddings).flatten()
        corr, _ = spearmanr(pc1, props_true[:, 0])
        corr = 0.0 if np.isnan(corr) else corr

        # ---- AA-level embeddings ----
        aa_emb = np.array([
            np.mean(embeddings[[i for i, c in enumerate(unique_codons) if codon_to_aa[c] == aa]], axis=0)
            for aa in aa_list
        ])
        aa_props = np.array([aa_to_props[aa].numpy() for aa in aa_list])

        # ---- AA-level KNN (LOO) ----
        knn_aa = KNeighborsClassifier(n_neighbors=3)
        loo_aa = LeaveOneOut()
        y_true_aa, y_pred_aa = [], []
        aa_labels = np.arange(20)
        for train_idx, test_idx in loo_aa.split(aa_emb):
            knn_aa.fit(aa_emb[train_idx], aa_labels[train_idx])
            y_pred_aa.append(knn_aa.predict(aa_emb[test_idx])[0])
            y_true_aa.append(aa_labels[test_idx][0])
        aa_knn = accuracy_score(y_true_aa, y_pred_aa)

        # ---- AA-level PAS (global) ----
        dist_pred_aa = pairwise_distances(aa_emb, metric='cosine')
        dist_real_aa = pairwise_distances(aa_props, metric='cosine')
        triu = np.triu_indices_from(dist_real_aa, k=1)
        p = dist_pred_aa[triu[0], triu[1]]
        r = dist_real_aa[triu[0], triu[1]]
        aa_pas = pearsonr(p, r)[0] if np.std(p)>0 and np.std(r)>0 else 0.0
        aa_pas = max(0, aa_pas)

        # ---- AA-level EAS (global) ----
        aa_eas = 0.0
        if blosum_sim_matrix is not None:
            sim_ours_aa = 1 - dist_pred_aa
            blos_np = blosum_sim_matrix.cpu().numpy()
            aa_eas = pearsonr(sim_ours_aa[triu[0], triu[1]], blos_np[triu[0], triu[1]])[0]
            if np.isnan(aa_eas):
                aa_eas = 0.0
            aa_eas = max(0, aa_eas)

        # ---- AA-level Avg_R (global) ----
        r_list_aa = []
        for i in range(9):
            lr_aa = LinearRegression()
            lr_aa.fit(aa_emb, aa_props[:, i])
            pred_aa = lr_aa.predict(aa_emb)
            r, _ = pearsonr(pred_aa, aa_props[:, i])
            r_list_aa.append(r if not np.isnan(r) else 0.0)
        aa_avg_r = np.mean(r_list_aa)

        results = {
            'Codon_KNN': codon_knn,
            'Codon_Avg_R': codon_avg_r,
            'Codon_RMSE': codon_rmse,
            'Intra_Inter_Ratio': intra_ratio,
            'PC1_Hydrophobicity_Corr': corr,
            'AA_KNN': aa_knn,
            'AA_PAS': aa_pas,
            'AA_EAS': aa_eas,
            'AA_Avg_R': aa_avg_r,
        }
        return results, embeddings, group_ids, aa_names, unique_codons

    except Exception as e:
        print(f"❌ evaluate_full_mixed exception: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None

# ==================== Plotting Functions (21 plots) ====================
# (All plotting functions are kept identical, only comments are translated)
def plot_loss_curve(loss_history, save_dir='./'):
    plt.figure(figsize=(8,5))
    plt.plot(loss_history, color=COLORS['blue'], linewidth=2)
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Training Loss')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/loss_curve.svg', format='svg')
    plt.close()
    print("📊 1. loss_curve.svg")

def plot_tsne(embeddings, group_ids, aa_names, save_dir='./'):
    tsne = TSNE(n_components=2, perplexity=10, random_state=42)
    emb_2d = tsne.fit_transform(embeddings)
    plt.figure(figsize=(14,10))
    scatter = plt.scatter(emb_2d[:,0], emb_2d[:,1], c=group_ids, cmap='tab20', s=120, edgecolors='black', linewidth=0.5)
    annotated = set()
    for i, name in enumerate(aa_names):
        if name not in annotated:
            plt.annotate(name, (emb_2d[i,0], emb_2d[i,1]), fontsize=9, alpha=0.8,
                         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.6))
            annotated.add(name)
    plt.title("t-SNE of Codon Embeddings (Colored by Amino Acid)")
    plt.colorbar(scatter, ticks=range(20), label='Amino Acid Group')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/tsne.svg', format='svg')
    plt.close()
    print("📊 2. tsne.svg")

def plot_tsne_with_ellipses(embeddings, group_ids, aa_names, save_dir='./', confidence=0.95):
    tsne = TSNE(n_components=2, perplexity=10, random_state=42)
    emb_2d = tsne.fit_transform(embeddings)
    fig, ax = plt.subplots(figsize=(14, 10))
    scatter = ax.scatter(emb_2d[:, 0], emb_2d[:, 1], c=group_ids, cmap='tab20', s=120, edgecolors='black', linewidth=0.5)
    chi2_val = chi2.ppf(confidence, df=2)
    unique_groups = np.unique(group_ids)
    for g in unique_groups:
        idxs = np.where(group_ids == g)[0]
        points = emb_2d[idxs]
        if len(points) < 2: continue
        mean = np.mean(points, axis=0)
        cov = np.cov(points, rowvar=False)
        try:
            eigvals, eigvecs = np.linalg.eigh(cov)
        except:
            continue
        width = 2 * np.sqrt(chi2_val * eigvals[1])
        height = 2 * np.sqrt(chi2_val * eigvals[0])
        angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
        ellipse = Ellipse(xy=mean, width=width, height=height, angle=angle,
                          edgecolor='black', facecolor=plt.cm.tab20(g / 20), alpha=0.25, linewidth=1.5)
        ax.add_patch(ellipse)
    annotated = set()
    for i, name in enumerate(aa_names):
        if name not in annotated:
            ax.annotate(name, (emb_2d[i,0], emb_2d[i,1]), fontsize=9, alpha=0.8,
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.6))
            annotated.add(name)
    ax.set_title("t-SNE with 95% Confidence Ellipses")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    plt.colorbar(scatter, ticks=range(20), label='Amino Acid Group')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/tsne_with_ellipses.svg', format='svg')
    plt.close()
    print("📊 2b. tsne_with_ellipses.svg")

def plot_benchmark(unique_codons, embeddings, save_dir='./'):
    try:
        from scoring_matrices import ScoringMatrix
        blosum62 = ScoringMatrix.from_name("BLOSUM62")
        emb_blosum = []
        for codon in unique_codons:
            aa1 = aa3_to_1[codon_to_aa[codon]]
            row = [blosum62[aa1, other] if (aa1, other) in blosum62 else blosum62[other, aa1] for other in all_aa1]
            emb_blosum.append(row)
        emb_blosum = np.array(emb_blosum)
    except:
        emb_blosum = np.random.randn(61, 20)
    enc = OneHotEncoder(sparse_output=False)
    emb_onehot = enc.fit_transform(np.array(unique_codons).reshape(-1,1))
    emb_ours = embeddings
    group_ids_arr = np.array([codon_to_group[c] for c in unique_codons])
    def eval_knn(X, y):
        knn = KNeighborsClassifier(n_neighbors=3)
        scores = cross_val_score(knn, X, y, cv=5, scoring='accuracy')
        return scores.mean(), scores.std()
    acc1, std1 = eval_knn(emb_onehot, group_ids_arr)
    acc2, std2 = eval_knn(emb_blosum, group_ids_arr)
    acc3, std3 = eval_knn(emb_ours, group_ids_arr)
    plt.figure(figsize=(8,6))
    methods = ['One-hot', 'BLOSUM62', 'Ours']
    accs = [acc1, acc2, acc3]; stds = [std1, std2, std3]
    bars = plt.bar(methods, accs, yerr=stds, capsize=10, color=BAR_COLORS, edgecolor='black', linewidth=1.2)
    plt.ylabel('5-Fold CV Accuracy')
    plt.title('Codon-level KNN Benchmark')
    plt.ylim(0,1.05)
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02, f'{acc:.3f}', ha='center', va='bottom')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/benchmark.svg', format='svg')
    plt.close()
    print("📊 3. benchmark.svg")

def plot_benchmark_aa_level(unique_codons, embeddings, aa_emb_ours, save_dir='./'):
    aa_onehot = np.eye(20)
    try:
        from scoring_matrices import ScoringMatrix
        blosum62 = ScoringMatrix.from_name("BLOSUM62")
        aa_blosum = []
        for aa in aa_list:
            aa1 = aa3_to_1[aa]
            row = [blosum62[aa1, other] if (aa1, other) in blosum62 else blosum62[other, aa1] for other in all_aa1]
            aa_blosum.append(row)
        aa_blosum = np.array(aa_blosum)
    except:
        aa_blosum = np.random.randn(20,20)
    aa_labels = np.arange(20)
    def eval_knn_loo(X, y):
        knn = KNeighborsClassifier(n_neighbors=3)
        loo = LeaveOneOut()
        y_true, y_pred = [], []
        for train_idx, test_idx in loo.split(X):
            knn.fit(X[train_idx], y[train_idx])
            y_pred.append(knn.predict(X[test_idx])[0])
            y_true.append(y[test_idx][0])
        return accuracy_score(y_true, y_pred)
    acc_onehot = eval_knn_loo(aa_onehot, aa_labels)
    acc_blosum = eval_knn_loo(aa_blosum, aa_labels)
    acc_ours = eval_knn_loo(aa_emb_ours, aa_labels)
    plt.figure(figsize=(8,6))
    methods = ['One-hot (aa)', 'BLOSUM62 (aa)', 'Ours (aa)']
    accs = [acc_onehot, acc_blosum, acc_ours]
    bars = plt.bar(methods, accs, color=BAR_COLORS, edgecolor='black', linewidth=1.2)
    plt.ylabel('Leave-One-Out Accuracy')
    plt.title('Amino Acid Level Benchmark')
    plt.ylim(0,1.05)
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02, f'{acc:.3f}', ha='center', va='bottom')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/benchmark_aa.svg', format='svg')
    plt.close()
    print("📊 3b. benchmark_aa.svg")

def plot_pas(aa_emb_ours, save_dir='./'):
    aa_onehot = np.eye(20)
    try:
        from scoring_matrices import ScoringMatrix
        blosum62 = ScoringMatrix.from_name("BLOSUM62")
        aa_blosum = []
        for aa in aa_list:
            aa1 = aa3_to_1[aa]
            row = [blosum62[aa1, other] if (aa1, other) in blosum62 else blosum62[other, aa1] for other in all_aa1]
            aa_blosum.append(row)
        aa_blosum = np.array(aa_blosum)
    except:
        aa_blosum = np.random.randn(20,20)
    props_array = np.array([aa_to_props[aa].numpy() for aa in aa_list])
    def calc_pas(emb_method, props_array):
        dist_pred = pairwise_distances(emb_method, metric='cosine')
        dist_real = pairwise_distances(props_array, metric='cosine')
        triu = np.triu_indices_from(dist_real, k=1)
        p = dist_pred[triu[0], triu[1]]
        r = dist_real[triu[0], triu[1]]
        if np.std(p)==0 or np.std(r)==0: return np.nan
        return pearsonr(p, r)[0]
    score_ours = calc_pas(aa_emb_ours, props_array)
    score_onehot = calc_pas(aa_onehot, props_array)
    score_blosum = calc_pas(aa_blosum, props_array)
    fig, axes = plt.subplots(2,3,figsize=(18,12))
    matrices = [
        (pairwise_distances(props_array, metric='cosine'), 'Real Physicochemical', 'viridis'),
        (pairwise_distances(aa_onehot, metric='cosine'), f'One-hot (PAS={score_onehot:.3f})', 'Reds'),
        (pairwise_distances(aa_blosum, metric='cosine'), f'BLOSUM62 (PAS={score_blosum:.3f})', 'Blues'),
        (pairwise_distances(aa_emb_ours, metric='cosine'), f'Ours (PAS={score_ours:.3f})', 'Greens')
    ]
    for idx,(mat,title,cmap) in enumerate(matrices):
        ax = axes[idx//2, idx%2]
        im = ax.imshow(mat, cmap=cmap, interpolation='nearest')
        ax.set_xticks(range(20)); ax.set_yticks(range(20))
        ax.set_xticklabels(aa_list, rotation=90, fontsize=8)
        ax.set_yticklabels(aa_list, fontsize=8)
        ax.set_title(title, fontsize=12)
        plt.colorbar(im, ax=ax, fraction=0.046)
    ax_bar = axes[1,2]
    ax_bar.bar(['One-hot','BLOSUM62','Ours'], [score_onehot, score_blosum, score_ours],
               color=BAR_COLORS, edgecolor='black', linewidth=1.2)
    ax_bar.set_ylabel('PAS (Pearson R)')
    ax_bar.set_title('Physicochemical Alignment Score')
    ax_bar.set_ylim(0,1.05)
    for i,sc in enumerate([score_onehot, score_blosum, score_ours]):
        ax_bar.text(i, sc+0.02, f'{sc:.3f}', ha='center')
    ax_bar.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/physicochemical_alignment.svg', format='svg')
    plt.close()
    print("📊 4. physicochemical_alignment.svg")

def plot_pc123_correlations(embeddings, props_true, save_dir='./'):
    pca = PCA(n_components=3)
    pc_scores = pca.fit_transform(embeddings)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for idx_pc, (ax, pc) in enumerate(zip(axes, [pc_scores[:, i] for i in range(3)])):
        corrs = [spearmanr(pc, props_true[:, i])[0] for i in range(9)]
        p_vals = [spearmanr(pc, props_true[:, i])[1] for i in range(9)]
        bars = ax.bar(prop_names, corrs,
                      color=[COLORS['blue'] if c>0 else COLORS['red'] for c in corrs],
                      edgecolor='black', linewidth=1.2)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax.axhline(y=0.6, color='gray', linestyle='--', linewidth=1.5, alpha=0.5, label='|r| = 0.6')
        ax.axhline(y=-0.6, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
        for i, (bar, corr, p_val) in enumerate(zip(bars, corrs, p_vals)):
            y_offset = 0.05 if abs(corr) > 0.05 else 0.08
            va = 'bottom' if corr >= 0 else 'top'
            ax.text(bar.get_x()+bar.get_width()/2, corr + np.sign(corr)*y_offset,
                    f'{corr:.2f}', ha='center', va=va, fontsize=8, fontweight='bold')
            if p_val < 0.001:
                ax.text(bar.get_x()+bar.get_width()/2, corr + np.sign(corr)*(y_offset+0.05), '***', ha='center', va=va, fontsize=10)
            elif p_val < 0.01:
                ax.text(bar.get_x()+bar.get_width()/2, corr + np.sign(corr)*(y_offset+0.04), '**', ha='center', va=va, fontsize=10)
            elif p_val < 0.05:
                ax.text(bar.get_x()+bar.get_width()/2, corr + np.sign(corr)*(y_offset+0.03), '*', ha='center', va=va, fontsize=10)
        ax.set_ylabel(f'Spearman Correlation with PC{idx_pc+1}')
        ax.set_title(f'PC{idx_pc+1} vs Physicochemical Properties')
        ax.set_ylim(-1.1, 1.1)
        ax.legend(loc='upper right')
        ax.grid(axis='y', alpha=0.2)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    plt.suptitle('Correlation of Principal Components (PC1-PC3) with AAIndex Properties')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/pc123_correlations.svg', format='svg')
    plt.close()
    print("📊 11b. pc123_correlations.svg")

def plot_pc1_correlations(embeddings, props_true, save_dir='./'):
    pca = PCA(n_components=1)
    pc1 = pca.fit_transform(embeddings).flatten()
    corrs = [spearmanr(pc1, props_true[:, i])[0] for i in range(9)]
    p_vals = [spearmanr(pc1, props_true[:, i])[1] for i in range(9)]
    fig, ax = plt.subplots(figsize=(10,6))
    bars = ax.bar(prop_names, corrs, color=[COLORS['blue'] if c>0 else COLORS['red'] for c in corrs], edgecolor='black', linewidth=1.2)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.axhline(y=0.6, color='gray', linestyle='--', linewidth=1.5, alpha=0.5, label='|r| = 0.6')
    ax.axhline(y=-0.6, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
    for i, (bar, corr, p_val) in enumerate(zip(bars, corrs, p_vals)):
        y_offset = 0.05 if abs(corr) > 0.05 else 0.08
        va = 'bottom' if corr >= 0 else 'top'
        ax.text(bar.get_x()+bar.get_width()/2, corr + np.sign(corr)*y_offset,
                f'{corr:.2f}', ha='center', va=va, fontsize=9, fontweight='bold')
        if p_val < 0.001:
            ax.text(bar.get_x()+bar.get_width()/2, corr + np.sign(corr)*(y_offset+0.05), '***', ha='center', va=va, fontsize=12)
        elif p_val < 0.01:
            ax.text(bar.get_x()+bar.get_width()/2, corr + np.sign(corr)*(y_offset+0.04), '**', ha='center', va=va, fontsize=12)
        elif p_val < 0.05:
            ax.text(bar.get_x()+bar.get_width()/2, corr + np.sign(corr)*(y_offset+0.03), '*', ha='center', va=va, fontsize=12)
    ax.set_ylabel('Spearman Correlation with PC1')
    ax.set_title('PC1 vs Physicochemical Properties')
    ax.set_ylim(-1.1, 1.1)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.2)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/pc1_correlations.svg', format='svg')
    plt.close()
    print("📊 11. pc1_correlations.svg")

def plot_property_correlation_matrix(props_true, save_dir='./'):
    n_props = len(prop_names)
    corr_matrix = np.zeros((n_props, n_props))
    for i in range(n_props):
        for j in range(n_props):
            corr_matrix[i,j] = spearmanr(props_true[:, i], props_true[:, j])[0]
    fig, ax = plt.subplots(figsize=(10,8))
    im = ax.imshow(corr_matrix, cmap=DIVERGING_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(np.arange(n_props)); ax.set_yticks(np.arange(n_props))
    ax.set_xticklabels(prop_names, rotation=45, ha='right')
    ax.set_yticklabels(prop_names)
    for i in range(n_props):
        for j in range(n_props):
            ax.text(j, i, f'{corr_matrix[i, j]:.2f}', ha='center', va='center',
                    color='white' if abs(corr_matrix[i, j]) > 0.6 else 'black', fontsize=8)
    plt.colorbar(im, ax=ax, label='Spearman Correlation')
    ax.set_title('Correlation Matrix of 9 AAIndex Properties')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/property_correlation_matrix.svg', format='svg')
    plt.close()
    print("📊 12. property_correlation_matrix.svg")

def plot_mutation_distance_landscape(aa_emb_ours, save_dir='./'):
    print("\n🧬 Generating mutation distance landscape (MDS)...")
    from sklearn.manifold import MDS
    dist_ours = pairwise_distances(aa_emb_ours, metric='cosine')
    try:
        from scoring_matrices import ScoringMatrix
        blosum62 = ScoringMatrix.from_name("BLOSUM62")
        aa1_list = [aa3_to_1[aa] for aa in aa_list]
        blosum_raw = np.zeros((20,20))
        for i, aa1_i in enumerate(aa1_list):
            for j, aa1_j in enumerate(aa1_list):
                try:
                    blosum_raw[i,j] = blosum62[aa1_i, aa1_j]
                except KeyError:
                    blosum_raw[i,j] = blosum62[aa1_j, aa1_i]
        blosum_norm = (blosum_raw - blosum_raw.min()) / (blosum_raw.max() - blosum_raw.min() + 1e-8)
        dist_blosum = 1 - blosum_norm
        use_blosum = True
    except:
        use_blosum = False
        print("⚠️ Cannot load BLOSUM62, showing only model landscape")
    mds_ours = MDS(n_components=2, dissimilarity='precomputed', random_state=42, normalized_stress=False)
    coords_ours = mds_ours.fit_transform(dist_ours)
    if use_blosum:
        mds_blosum = MDS(n_components=2, dissimilarity='precomputed', random_state=42, normalized_stress=False)
        coords_blosum = mds_blosum.fit_transform(dist_blosum)
    tab20_colors = plt.cm.tab20(np.linspace(0, 1, 20))
    color_map = {aa: tab20_colors[i] for i, aa in enumerate(aa_list)}
    fig, axes = plt.subplots(1, 2 if use_blosum else 1, figsize=(16 if use_blosum else 8, 7))
    if not use_blosum:
        axes = [axes]
    def draw_landscape(ax, coords, title):
        for idx, aa in enumerate(aa_list):
            x, y = coords[idx, 0], coords[idx, 1]
            ax.scatter(x, y, s=300, color=color_map[aa], edgecolors='black', linewidth=1.5, zorder=3)
            ax.annotate(aa, (x, y), fontsize=14, fontweight='bold', ha='center', va='center', color='white')
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('MDS 1'); ax.set_ylabel('MDS 2')
        ax.grid(alpha=0.2)
    draw_landscape(axes[0], coords_ours, 'Model: Physicochemical Landscape')
    if use_blosum:
        draw_landscape(axes[1], coords_blosum, 'BLOSUM62: Evolutionary Landscape')
    plt.suptitle('Mutation Distance Landscape: Model vs Evolution', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/mutation_distance_landscape.svg', format='svg')
    plt.close()
    print("📊 17. mutation_distance_landscape.svg")

def generate_mutation_distance_table(aa_emb_ours, save_dir='./'):
    print("\n📊 Generating amino‑acid pair mutation distance ranking...")
    dist_ours = pairwise_distances(aa_emb_ours, metric='cosine')
    try:
        from scoring_matrices import ScoringMatrix
        blosum62 = ScoringMatrix.from_name("BLOSUM62")
        aa1_list = [aa3_to_1[aa] for aa in aa_list]
        blosum_raw = np.zeros((20,20))
        for i, aa1_i in enumerate(aa1_list):
            for j, aa1_j in enumerate(aa1_list):
                try:
                    blosum_raw[i,j] = blosum62[aa1_i, aa1_j]
                except KeyError:
                    blosum_raw[i,j] = blosum62[aa1_j, aa1_i]
        blosum_norm = (blosum_raw - blosum_raw.min()) / (blosum_raw.max() - blosum_raw.min() + 1e-8)
        dist_blosum = 1 - blosum_norm
        use_blosum = True
    except:
        use_blosum = False
        print("⚠️ Cannot load BLOSUM62, outputting only model distances")
    pairs = []
    for i in range(20):
        for j in range(i+1, 20):
            d_ours = dist_ours[i, j]
            d_blos = dist_blosum[i, j] if use_blosum else np.nan
            pairs.append({
                'AA1': aa_list[i],
                'AA2': aa_list[j],
                'Model_Distance': d_ours,
                'BLOSUM_Distance': d_blos,
                'Diff': d_ours - d_blos if use_blosum else np.nan
            })
    df = pd.DataFrame(pairs)
    df_sorted = df.sort_values('Model_Distance', ascending=False)
    df_sorted.to_csv(f'{save_dir}/mutation_distance_ranking.csv', index=False)
    print(f"📄 Ranking table saved to {save_dir}/mutation_distance_ranking.csv")
    return df_sorted

def plot_position_sensitivity(model, device, unique_codons, save_dir='./'):
    model.eval()
    base_list = ['A','C','G','T']
    base_to_id = {'A':0,'C':1,'G':2,'T':3,'U':3}
    sensitivity_matrix = np.zeros((3,9))
    for codon_str in tqdm(unique_codons, desc="Sensitivity"):
        codon_base = [base_to_id[ch] for ch in codon_str]
        for pos in range(3):
            preds = []
            for base in base_list:
                mutated = codon_base.copy()
                mutated[pos] = base_to_id[base]
                codon_tensor = torch.tensor([mutated], dtype=torch.long).to(device)
                with torch.no_grad():
                    _, props_pred = model(codon_tensor)
                    preds.append(props_pred.cpu().numpy().flatten())
            variance = np.var(np.array(preds), axis=0, ddof=1)
            sensitivity_matrix[pos, :] += variance
    sensitivity_matrix /= len(unique_codons)
    plt.figure(figsize=(12,6))
    im = plt.imshow(sensitivity_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, extent=[0,9,3,0])
    plt.xticks(np.arange(9)+0.5, prop_names, rotation=45, ha='right')
    plt.yticks(np.arange(3)+0.5, ['Position 1','Position 2','Position 3'])
    for i in range(3):
        for j in range(9):
            val = sensitivity_matrix[i,j]
            if val > 0.001:
                color = 'white' if val > np.median(sensitivity_matrix)*1.5 else 'black'
                plt.text(j+0.5, i+0.5, f'{val:.3f}', ha='center', va='center', color=color, fontsize=8)
    plt.title('Position-Property Sensitivity')
    plt.colorbar(im, label='Variance')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/position_property_heatmap.svg', format='svg')
    plt.close()
    print("📊 5. position_property_heatmap.svg")

def plot_base_embedding_similarity(model, save_dir='./'):
    emb1 = model.emb1.weight.detach().cpu().numpy()
    emb2 = model.emb2.weight.detach().cpu().numpy()
    emb3 = model.emb3.weight.detach().cpu().numpy()
    all_vecs = np.vstack([emb1, emb2, emb3])
    sim = 1 - pairwise_distances(all_vecs, metric='cosine')
    labels = [f'{p}{b}' for p in [1,2,3] for b in ['A','C','G','T']]
    plt.figure(figsize=(10,8))
    im = plt.imshow(sim, cmap=DIVERGING_CMAP, vmin=-1, vmax=1)
    plt.xticks(range(12), labels, rotation=45)
    plt.yticks(range(12), labels)
    plt.colorbar(im, label='Cosine Similarity')
    for l in [3.5, 7.5]:
        plt.axhline(y=l, color='black', linestyle='--', linewidth=1.5)
        plt.axvline(x=l, color='black', linestyle='--', linewidth=1.5)
    plt.title('Similarity of 12 Position-Specific Base Embeddings')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/base_embedding_similarity.svg', format='svg')
    plt.close()
    print("📊 6. base_embedding_similarity.svg")

def plot_position_interaction(embeddings, unique_codons, save_dir='./'):
    pos_bases = np.array([[BASE_TO_ID[ch] for ch in c] for c in unique_codons])
    global_mean = np.mean(embeddings, axis=0)
    main_effects = []
    for pos in range(3):
        means = [np.mean(embeddings[np.where(pos_bases[:,pos]==b)[0]], axis=0) if len(np.where(pos_bases[:,pos]==b)[0])>0 else global_mean for b in range(4)]
        means = np.array(means)
        main_effects.append(np.mean([np.linalg.norm(m - global_mean)**2 for m in means]))
    inter_12 = []
    for p1,p2 in [(0,1),(0,2),(1,2)]:
        groups = {}
        for i in range(61):
            key = (pos_bases[i,p1], pos_bases[i,p2])
            groups.setdefault(key, []).append(embeddings[i])
        means = [np.mean(v, axis=0) for v in groups.values()]
        mean_var = np.mean([np.linalg.norm(m - global_mean)**2 for m in means])
        inter = max(0, mean_var - main_effects[p1] - main_effects[p2])
        inter_12.append(inter)
    groups_all = {}
    for i in range(61):
        key = (pos_bases[i,0], pos_bases[i,1], pos_bases[i,2])
        groups_all.setdefault(key, []).append(embeddings[i])
    means_all = [np.mean(v, axis=0) for v in groups_all.values()]
    mean_var_all = np.mean([np.linalg.norm(m - global_mean)**2 for m in means_all])
    inter_all = max(0, mean_var_all - main_effects[0] - main_effects[1] - main_effects[2] - inter_12[0] - inter_12[1] - inter_12[2])
    total = sum(main_effects) + sum(inter_12) + inter_all
    main_pcts = [m/total*100 for m in main_effects]
    inter12_pcts = [i/total*100 for i in inter_12]
    inter_all_pct = inter_all/total*100
    labels = ['Pos1','Pos2','Pos3','Inter(1-2)','Inter(1-3)','Inter(2-3)','Inter(1-2-3)']
    values = main_pcts + inter12_pcts + [inter_all_pct]
    colors = [COLORS['blue'], COLORS['orange'], COLORS['green'], COLORS['red'], COLORS['purple'], COLORS['brown'], COLORS['pink']]
    plt.figure(figsize=(10,6))
    bars = plt.bar(labels, values, color=colors, edgecolor='black', linewidth=1.2)
    plt.ylabel('Variance Contribution (%)')
    plt.title('Variance Decomposition')
    plt.ylim(0,100)
    for bar,val in zip(bars, values):
        plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5, f'{val:.1f}%', ha='center', va='bottom')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/position_interaction.svg', format='svg')
    plt.close()
    print("📊 7. position_interaction.svg")

def plot_regression_scatter(model, device, unique_codons, save_dir='./'):
    model.eval()
    codon_tensors = torch.tensor([[BASE_TO_ID[ch] for ch in c] for c in unique_codons], dtype=torch.long).to(device)
    with torch.no_grad():
        _, props_pred = model(codon_tensors)
        props_pred = props_pred.cpu().numpy()
    props_true = np.array([codon_to_props[c].numpy() for c in unique_codons])
    aa_pred, aa_true = [], []
    for aa in aa_list:
        idxs = [i for i, c in enumerate(unique_codons) if codon_to_aa[c] == aa]
        aa_pred.append(np.mean(props_pred[idxs], axis=0))
        aa_true.append(np.mean(props_true[idxs], axis=0))
    aa_pred = np.array(aa_pred)
    aa_true = np.array(aa_true)
    tab20_colors = plt.cm.tab20(np.linspace(0, 1, 20))
    aa_color_map = {aa: tab20_colors[i] for i, aa in enumerate(aa_list)}
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    for i, ax in enumerate(axes.flatten()):
        for idx, aa in enumerate(aa_list):
            color = aa_color_map[aa]
            ax.scatter(aa_true[idx, i], aa_pred[idx, i],
                       s=80, color=color, edgecolors='black', linewidth=0.8, alpha=0.8)
        minv = min(aa_true[:, i].min(), aa_pred[:, i].min())
        maxv = max(aa_true[:, i].max(), aa_pred[:, i].max())
        ax.plot([minv, maxv], [minv, maxv], 'r--', alpha=0.7, linewidth=1.5)
        r, _ = pearsonr(aa_pred[:, i], aa_true[:, i])
        ax.set_xlabel('True')
        ax.set_ylabel('Predicted')
        ax.set_title(f'{prop_names[i]}\nR = {r:.4f}')
        ax.grid(alpha=0.3)
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=aa_color_map[aa], edgecolor='black', label=aa)
                       for aa in aa_list]
    fig.legend(handles=legend_elements, loc='center right',
               bbox_to_anchor=(1.05, 0.5), title='Amino Acids', ncol=2)
    plt.suptitle('Predicted vs True Physicochemical Properties (Amino Acid Level)')
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    plt.savefig(f'{save_dir}/regression_scatter.svg', format='svg')
    plt.close()
    print("📊 8. regression_scatter.svg")

def plot_confusion_matrix(embeddings, group_ids, save_dir='./'):
    knn = KNeighborsClassifier(n_neighbors=3)
    loo = LeaveOneOut()
    y_true, y_pred = [], []
    for train_idx, test_idx in loo.split(embeddings):
        knn.fit(embeddings[train_idx], group_ids[train_idx])
        y_pred.append(knn.predict(embeddings[test_idx])[0])
        y_true.append(group_ids[test_idx][0])
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(12,10))
    im = plt.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(im, label='Accuracy per class')
    plt.xticks(range(20), aa_list, rotation=90)
    plt.yticks(range(20), aa_list)
    plt.xlabel('Predicted'); plt.ylabel('True')
    plt.title('KNN Leave-One-Out Confusion Matrix')
    for i in range(20):
        for j in range(20):
            if cm_norm[i,j] > 0.01:
                plt.text(j, i, f'{cm_norm[i,j]:.2f}', ha='center', va='center', fontsize=7)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/confusion_matrix.svg', format='svg')
    plt.close()
    print("📊 9. confusion_matrix.svg")

def plot_tsne_gradients(embeddings, unique_codons, save_dir='./'):
    tsne = TSNE(n_components=2, perplexity=10, random_state=42)
    emb_2d = tsne.fit_transform(embeddings)
    props_true = np.array([codon_to_props[c].numpy() for c in unique_codons])
    fig, axes = plt.subplots(3,3,figsize=(18,18))
    for i, ax in enumerate(axes.flatten()):
        sc = ax.scatter(emb_2d[:,0], emb_2d[:,1], c=props_true[:,i], cmap=HEATMAP_CMAP, s=80, edgecolors='black', linewidth=0.3)
        ax.set_title(prop_names[i], fontsize=12)
        ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
        plt.colorbar(sc, ax=ax, label=prop_names[i])
        ax.grid(alpha=0.2)
    plt.suptitle('Physicochemical Landscapes of the Embedding Space')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/tsne_physicochemical_gradients.svg', format='svg')
    plt.close()
    print("📊 10. tsne_physicochemical_gradients.svg")

def plot_codon_trajectories(embeddings, unique_codons, save_dir='./'):
    tsne = TSNE(n_components=2, perplexity=10, random_state=42)
    emb_2d = tsne.fit_transform(embeddings)
    target_aas = ['Leu', 'Ser', 'Arg', 'Val', 'Lys', 'Glu', 'Gly', 'Tyr']
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, aa in zip(axes.flatten(), target_aas):
        idxs = [i for i, c in enumerate(unique_codons) if codon_to_aa[c] == aa]
        points = emb_2d[idxs]
        ax.scatter(points[:, 0], points[:, 1], s=100, color=COLORS['red'], edgecolors='black')
        pc1_vals = [embeddings[i][0] for i in idxs]
        sorted_idxs = [idxs[i] for i in np.argsort(pc1_vals)]
        sorted_points = emb_2d[sorted_idxs]
        ax.plot(sorted_points[:, 0], sorted_points[:, 1], color=COLORS['blue'], alpha=0.7, linewidth=2)
        for i, idx in enumerate(idxs):
            ax.annotate(unique_codons[idx], (emb_2d[idx, 0], emb_2d[idx, 1]), fontsize=7)
        ax.set_title(f'{aa} ({len(idxs)} codons)')
        ax.grid(alpha=0.2)
    plt.suptitle('Codon Trajectories within Amino Acid Groups')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/codon_trajectories.svg', format='svg')
    plt.close()
    print("📊 14. codon_trajectories.svg")

def plot_physicochemical_landscape(embeddings, props_true, save_dir='./'):
    tsne = TSNE(n_components=2, perplexity=10, random_state=42)
    emb_2d = tsne.fit_transform(embeddings)
    fig, axes = plt.subplots(3,3,figsize=(18,18))
    for i, ax in enumerate(axes.flatten()):
        values = props_true[:, i]
        grid_x, grid_y = np.meshgrid(np.linspace(emb_2d[:,0].min()-1, emb_2d[:,0].max()+1, 100),
                                     np.linspace(emb_2d[:,1].min()-1, emb_2d[:,1].max()+1, 100))
        grid_z = griddata(emb_2d, values, (grid_x, grid_y), method='cubic', fill_value=np.nan)
        contour = ax.contourf(grid_x, grid_y, grid_z, levels=20, cmap=HEATMAP_CMAP, alpha=0.7)
        ax.scatter(emb_2d[:,0], emb_2d[:,1], c=values, cmap=HEATMAP_CMAP, s=30, edgecolors='black', linewidth=0.3)
        ax.set_title(prop_names[i], fontsize=12)
        ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
        plt.colorbar(contour, ax=ax, label=prop_names[i])
        ax.grid(alpha=0.2)
    plt.suptitle('Physicochemical Landscapes of the Embedding Space')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/physicochemical_landscape.svg', format='svg')
    plt.close()
    print("📊 15. physicochemical_landscape.svg")

def plot_model_vs_blosum_matrix(aa_emb_ours, save_dir='./'):
    try:
        from scoring_matrices import ScoringMatrix
        blosum62 = ScoringMatrix.from_name("BLOSUM62")
    except:
        print("⚠️ Skipping BLOSUM comparison plot")
        return
    sim_ours = 1 - pairwise_distances(aa_emb_ours, metric='cosine')
    aa1_list = [aa3_to_1[aa] for aa in aa_list]
    blosum_raw = np.zeros((20,20))
    for i, aa1_i in enumerate(aa1_list):
        for j, aa1_j in enumerate(aa1_list):
            try:
                blosum_raw[i,j] = blosum62[aa1_i, aa1_j]
            except KeyError:
                blosum_raw[i,j] = blosum62[aa1_j, aa1_i]
    blosum_norm = (blosum_raw - blosum_raw.min()) / (blosum_raw.max() - blosum_raw.min() + 1e-8)
    diff_matrix = sim_ours - blosum_norm
    fig, axes = plt.subplots(1,3,figsize=(18,6))
    im1 = axes[0].imshow(sim_ours, cmap='Blues', vmin=0, vmax=1)
    axes[0].set_xticks(range(20)); axes[0].set_yticks(range(20))
    axes[0].set_xticklabels(aa_list, rotation=90, fontsize=8)
    axes[0].set_yticklabels(aa_list, fontsize=8)
    axes[0].set_title('Model Similarity Matrix')
    plt.colorbar(im1, ax=axes[0])
    im2 = axes[1].imshow(blosum_norm, cmap='Blues', vmin=0, vmax=1)
    axes[1].set_xticks(range(20)); axes[1].set_yticks(range(20))
    axes[1].set_xticklabels(aa_list, rotation=90, fontsize=8)
    axes[1].set_yticklabels(aa_list, fontsize=8)
    axes[1].set_title('BLOSUM62 Normalized')
    plt.colorbar(im2, ax=axes[1])
    im3 = axes[2].imshow(diff_matrix, cmap=DIVERGING_CMAP, vmin=-0.3, vmax=0.3)
    axes[2].set_xticks(range(20)); axes[2].set_yticks(range(20))
    axes[2].set_xticklabels(aa_list, rotation=90, fontsize=8)
    axes[2].set_yticklabels(aa_list, fontsize=8)
    axes[2].set_title('Difference (Model - BLOSUM)')
    plt.colorbar(im3, ax=axes[2], label='Δ Similarity')
    plt.suptitle('Model vs BLOSUM62 Substitution Matrix Comparison')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/model_vs_blosum_matrix.svg', format='svg')
    plt.close()
    print("📊 16. model_vs_blosum_matrix.svg")

def plot_aa_substitution_network(aa_emb_ours, save_dir='./', threshold=0.4):
    try:
        import networkx as nx
    except ImportError:
        print("⚠️ networkx not installed, skipping network plot")
        return
    print("\n🧬 Drawing amino‑acid substitution network...")
    from sklearn.metrics.pairwise import cosine_similarity
    category_map = {}
    for aa in aa_list:
        if aa in ['I','L','V','A','M','F','W','P']:
            category_map[aa] = 'Hydrophobic'
        elif aa in ['R','K','H','D','E']:
            category_map[aa] = 'Charged'
        elif aa in ['N','Q','S','T','Y','C']:
            category_map[aa] = 'Polar'
        else:
            category_map[aa] = 'Special'
    sim_ours = cosine_similarity(aa_emb_ours)
    np.fill_diagonal(sim_ours, 0)
    try:
        from scoring_matrices import ScoringMatrix
        blosum62 = ScoringMatrix.from_name("BLOSUM62")
        aa1_list = [aa3_to_1[aa] for aa in aa_list]
        blosum_raw = np.zeros((20,20))
        for i, aa1_i in enumerate(aa1_list):
            for j, aa1_j in enumerate(aa1_list):
                try:
                    blosum_raw[i,j] = blosum62[aa1_i, aa1_j]
                except KeyError:
                    blosum_raw[i,j] = blosum62[aa1_j, aa1_i]
        blosum_norm = (blosum_raw - blosum_raw.min()) / (blosum_raw.max() - blosum_raw.min() + 1e-8)
        np.fill_diagonal(blosum_norm, 0)
        use_blosum = True
    except:
        use_blosum = False
        print("⚠️ Cannot load BLOSUM62, showing only model network")
    def create_graph(sim_matrix, threshold=0.4):
        G = nx.Graph()
        for aa in aa_list:
            G.add_node(aa, category=category_map[aa])
        for i in range(20):
            for j in range(i+1, 20):
                if sim_matrix[i,j] > threshold:
                    G.add_edge(aa_list[i], aa_list[j], weight=sim_matrix[i,j])
        return G
    G_ours = create_graph(sim_ours, threshold)
    if use_blosum:
        G_blosum = create_graph(blosum_norm, threshold)
    fig, axes = plt.subplots(1, 2 if use_blosum else 1, figsize=(18 if use_blosum else 10, 8))
    if not use_blosum:
        axes = [axes]
    pos_ours = nx.spring_layout(G_ours, seed=42, k=0.8, iterations=50)
    if use_blosum:
        pos_blosum = nx.spring_layout(G_blosum, seed=42, k=0.8, iterations=50)
    def draw_network(ax, G, pos, title):
        node_colors = [CATEGORY_COLORS[data['category']] for node, data in G.nodes(data=True)]
        edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
        edge_widths = [w*3.0 for w in edge_weights]
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=600, node_color=node_colors, edgecolors='black', linewidths=1.5)
        nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths, alpha=0.6, edge_color='gray')
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=10, font_weight='bold')
        ax.set_title(title, fontsize=13)
        ax.axis('off')
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=c, edgecolor='black', label=cat) for cat, c in CATEGORY_COLORS.items()]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
    draw_network(axes[0], G_ours, pos_ours, 'Model: Physicochemical Similarity Network')
    if use_blosum:
        draw_network(axes[1], G_blosum, pos_blosum, 'BLOSUM62: Evolutionary Similarity Network')
    plt.suptitle(f'Amino Acid Substitution Network (edges with similarity > {threshold:.2f})')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/aa_substitution_network.svg', format='svg')
    plt.close()
    print("📊 18. aa_substitution_network.svg")
    if use_blosum:
        diff_sim = sim_ours - blosum_norm
        G_diff = nx.Graph()
        for aa in aa_list:
            G_diff.add_node(aa, category=category_map[aa])
        for i in range(20):
            for j in range(i+1, 20):
                if (sim_ours[i,j] > threshold or blosum_norm[i,j] > threshold) and abs(diff_sim[i,j]) > 0.1:
                    G_diff.add_edge(aa_list[i], aa_list[j], weight=diff_sim[i,j])
        if len(G_diff.edges()) > 0:
            fig, ax = plt.subplots(figsize=(10,8))
            pos_diff = nx.spring_layout(G_diff, seed=42, k=0.8, iterations=50)
            node_colors = [CATEGORY_COLORS[data['category']] for node, data in G_diff.nodes(data=True)]
            edge_weights = [G_diff[u][v]['weight'] for u, v in G_diff.edges()]
            edge_colors = ['red' if w>0 else 'blue' for w in edge_weights]
            edge_widths = [abs(w)*5.0 for w in edge_weights]
            nx.draw_networkx_nodes(G_diff, pos_diff, ax=ax, node_size=600, node_color=node_colors, edgecolors='black', linewidths=1.5)
            nx.draw_networkx_edges(G_diff, pos_diff, ax=ax, width=edge_widths, alpha=0.7, edge_color=edge_colors)
            nx.draw_networkx_labels(G_diff, pos_diff, ax=ax, font_size=10, font_weight='bold')
            ax.set_title('Difference Network (Red: Model > BLOSUM, Blue: BLOSUM > Model)')
            ax.axis('off')
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor=c, edgecolor='black', label=cat) for cat, c in CATEGORY_COLORS.items()]
            ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
            plt.tight_layout()
            plt.savefig(f'{save_dir}/aa_substitution_network_diff.svg', format='svg')
            plt.close()
            print("📊 18b. aa_substitution_network_diff.svg (difference network)")

def query_evolutionary_substitutions(aa_name, aa_emb_ours, top_k=8, save_dir='./'):
    print(f"\n🔬 Querying evolutionary substitution preferences for '{aa_name}'...")
    if aa_name not in aa_list:
        print(f"❌ Amino acid {aa_name} not in list")
        return
    aa_idx = aa_list.index(aa_name)
    query_vec = aa_emb_ours[aa_idx].reshape(1,-1)
    from sklearn.metrics.pairwise import cosine_similarity
    sim_ours = cosine_similarity(query_vec, aa_emb_ours).flatten()
    try:
        from scoring_matrices import ScoringMatrix
        blosum62 = ScoringMatrix.from_name("BLOSUM62")
        aa1 = aa3_to_1[aa_name]
        blosum_scores = [blosum62[aa1, aa3_to_1[other]] if (aa1, aa3_to_1[other]) in blosum62 else blosum62[aa3_to_1[other], aa1] for other in aa_list]
    except:
        blosum_scores = None
        print("⚠️ scoring_matrices not installed, showing only model predictions")
    sorted_idx = np.argsort(sim_ours)[::-1]
    sorted_idx = [i for i in sorted_idx if i != aa_idx][:top_k]
    print(f"\n🏆 Model predicts {aa_name} most likely substitutes (Top {top_k}):")
    for i, idx in enumerate(sorted_idx):
        other = aa_list[idx]
        sim_val = sim_ours[idx]
        if blosum_scores is not None:
            print(f"   {i+1}. {other}: model sim = {sim_val:.4f} | BLOSUM62 = {blosum_scores[idx]:+.0f}")
        else:
            print(f"   {i+1}. {other}: model sim = {sim_val:.4f}")
    return sorted_idx, sim_ours[sorted_idx]

def plot_prediction_errors(model, device, unique_codons, save_dir='./'):
    model.eval()
    codon_tensors = torch.tensor([[BASE_TO_ID[ch] for ch in c] for c in unique_codons], dtype=torch.long).to(device)
    with torch.no_grad():
        _, props_pred = model(codon_tensors)
        props_pred = props_pred.cpu().numpy()
    props_true = np.array([codon_to_props[c].numpy() for c in unique_codons])
    aa_errors = {}
    for aa in aa_list:
        idxs = [i for i, c in enumerate(unique_codons) if codon_to_aa[c] == aa]
        pred_avg = np.mean(props_pred[idxs], axis=0)
        true_avg = np.mean(props_true[idxs], axis=0)
        aa_errors[aa] = np.abs(pred_avg - true_avg)
    error_matrix = np.array([aa_errors[aa] for aa in aa_list])
    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(error_matrix, cmap=ERROR_CMAP, vmin=0, vmax=0.01)
    ax.set_xticks(np.arange(9)); ax.set_yticks(np.arange(20))
    ax.set_xticklabels(prop_names, rotation=45, ha='right')
    ax.set_yticklabels(aa_list)
    ax.set_title('Prediction Absolute Error per Amino Acid per Property')
    plt.colorbar(im, ax=ax, label='Absolute Error (normalized)')
    for i in range(20):
        for j in range(9):
            val = error_matrix[i, j]
            if val > 0.001:
                ax.text(j, i, f'{val:.4f}', ha='center', va='center', color='white' if val > 0.005 else 'black', fontsize=7)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/prediction_errors.svg', format='svg')
    plt.close()
    print("📊 20. prediction_errors.svg")

def compare_predictions_with_true(model, device, unique_codons, n_repeats=5, save_dir='./'):
    print(f"\n📊 Generating prediction vs true comparison (n_repeats={n_repeats})...")
    model.eval()
    codon_tensors = torch.tensor([[BASE_TO_ID[ch] for ch in c] for c in unique_codons], dtype=torch.long).to(device)
    all_preds = []
    for _ in range(n_repeats):
        with torch.no_grad():
            _, props_pred = model(codon_tensors)
            all_preds.append(props_pred.cpu().numpy())
    props_pred_avg = np.mean(all_preds, axis=0)
    props_true = np.array([codon_to_props[c].numpy() for c in unique_codons])
    aa_true, aa_pred, aa_std = {}, {}, {}
    for aa in aa_list:
        idxs = [i for i, c in enumerate(unique_codons) if codon_to_aa[c] == aa]
        aa_true[aa] = np.mean(props_true[idxs], axis=0)
        aa_pred[aa] = np.mean(props_pred_avg[idxs], axis=0)
        aa_std[aa] = np.std(props_pred_avg[idxs], axis=0)
    rows = []
    for aa in aa_list:
        for i, prop in enumerate(prop_names):
            rows.append({
                'Amino_Acid': aa,
                'Property': prop,
                'True_Value': aa_true[aa][i],
                'Pred_Value': aa_pred[aa][i],
                'Std_Dev': aa_std[aa][i],
                'Abs_Error': abs(aa_pred[aa][i] - aa_true[aa][i])
            })
    df = pd.DataFrame(rows)
    df.to_csv(f'{save_dir}/prediction_vs_true.csv', index=False)
    print(f"📄 Comparison table saved to {save_dir}/prediction_vs_true.csv")
    error_matrix = np.array([[df[(df['Amino_Acid']==aa) & (df['Property']==prop)]['Abs_Error'].values[0] for prop in prop_names] for aa in aa_list])
    pred_matrix = np.array([[df[(df['Amino_Acid']==aa) & (df['Property']==prop)]['Pred_Value'].values[0] for prop in prop_names] for aa in aa_list])
    true_matrix = np.array([[df[(df['Amino_Acid']==aa) & (df['Property']==prop)]['True_Value'].values[0] for prop in prop_names] for aa in aa_list])
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))
    im1 = axes[0].imshow(true_matrix, cmap=HEATMAP_CMAP, vmin=0, vmax=1)
    axes[0].set_xticks(np.arange(9)); axes[0].set_yticks(np.arange(20))
    axes[0].set_xticklabels(prop_names, rotation=45, ha='right')
    axes[0].set_yticklabels(aa_list)
    axes[0].set_title('True Values')
    plt.colorbar(im1, ax=axes[0])
    im2 = axes[1].imshow(pred_matrix, cmap=HEATMAP_CMAP, vmin=0, vmax=1)
    axes[1].set_xticks(np.arange(9)); axes[1].set_yticks(np.arange(20))
    axes[1].set_xticklabels(prop_names, rotation=45, ha='right')
    axes[1].set_yticklabels(aa_list)
    axes[1].set_title('Predicted Values (5x avg)')
    plt.colorbar(im2, ax=axes[1])
    im3 = axes[2].imshow(error_matrix, cmap=ERROR_CMAP, vmin=0, vmax=0.01)
    axes[2].set_xticks(np.arange(9)); axes[2].set_yticks(np.arange(20))
    axes[2].set_xticklabels(prop_names, rotation=45, ha='right')
    axes[2].set_yticklabels(aa_list)
    axes[2].set_title('Absolute Error')
    plt.colorbar(im3, ax=axes[2], label='Error')
    for i in range(20):
        for j in range(9):
            val = error_matrix[i, j]
            if val > 0.0001:
                axes[2].text(j, i, f'{val:.4f}', ha='center', va='center', color='white' if val > 0.005 else 'black', fontsize=6)
    plt.suptitle(f'Prediction vs True Values (averaged over {n_repeats} repeats)')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/prediction_vs_true_heatmap.svg', format='svg')
    plt.close()
    print("📊 21. prediction_vs_true_heatmap.svg")
    return df

# ==================== Ablation Study ====================
def run_ablation_study(best_params, save_dir='./'):
    print("\n" + "="*70)
    print("🔬 Starting ablation study (4 variants, 100 epochs each, KNN with LOO)")
    print("="*70)

    ablation_dir = os.path.join(save_dir, 'ablation_results')
    os.makedirs(ablation_dir, exist_ok=True)

    variants = {
        'Full': best_params.copy(),
        'No_Contrast': {'lr': best_params['lr'], 'temp': best_params['temp'], 'lambda_reg': 1.0, 'lambda_pca': 0.0},
        'No_PCA': {'lr': best_params['lr'], 'temp': best_params['temp'], 'lambda_reg': best_params.get('lambda_reg', 0.5), 'lambda_pca': 0.0},
        'No_Outer': {'lr': best_params['lr'], 'temp': best_params['temp'], 'lambda_reg': best_params.get('lambda_reg', 0.5), 'lambda_pca': best_params['lambda_pca']}
    }

    summary_results = {'Variant': [], 'Codon_KNN': [], 'AA_KNN': [], 'AA_PAS': [], 'AA_EAS': [], 'Codon_Avg_R': [], 'AA_Avg_R': []}

    for name, params in variants.items():
        print(f"\n   ▶️ Running {name}...")
        use_outer = (name != 'No_Outer')
        model = CodonEncoder(use_outer=use_outer, dropout_rate=best_params.get('dropout_rate', 0.0)).to(DEVICE)
        optimizer = optim.AdamW(model.parameters(), lr=params['lr'])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ABLATION_EPOCHS, eta_min=1e-6)
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        model.train()

        for epoch in range(ABLATION_EPOCHS):
            epoch_loss = 0
            for batch_codons, batch_groups, batch_props in dataloader:
                batch_codons = batch_codons.to(DEVICE)
                batch_groups = batch_groups.to(DEVICE)
                batch_props = batch_props.to(DEVICE)
                optimizer.zero_grad()
                embeddings, props_pred = model(batch_codons)
                loss = joint_loss(embeddings, props_pred, batch_groups, batch_props,
                                  temp=params.get('temp', 0.35),
                                  lambda_reg=params.get('lambda_reg', 0.5),
                                  lambda_pca=params.get('lambda_pca', 0.065))
                if torch.isnan(loss):
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()
            scheduler.step()

        results, _, _, _, _ = evaluate_full_mixed(model, DEVICE)
        if results is None:
            continue

        summary_results['Variant'].append(name)
        summary_results['Codon_KNN'].append(results['Codon_KNN'])
        summary_results['AA_KNN'].append(results['AA_KNN'])
        summary_results['AA_PAS'].append(results['AA_PAS'])
        summary_results['AA_EAS'].append(results['AA_EAS'])
        summary_results['Codon_Avg_R'].append(results['Codon_Avg_R'])
        summary_results['AA_Avg_R'].append(results['AA_Avg_R'])

        print(f"      Codon_KNN={results['Codon_KNN']:.4f}, AA_PAS={results['AA_PAS']:.4f}, AA_EAS={results['AA_EAS']:.4f}")

    if len(summary_results['Variant']) > 0:
        df = pd.DataFrame(summary_results)
        df.to_csv(f'{ablation_dir}/ablation_summary.csv', index=False)
        print(f"\n📄 Ablation results saved to {ablation_dir}/ablation_summary.csv")

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        metrics = [
            ('Codon_KNN', 'Codon KNN (LOO)'),
            ('AA_KNN', 'AA KNN (LOO)'),
            ('AA_PAS', 'AA PAS (global)'),
            ('AA_EAS', 'AA EAS (global)'),
            ('Codon_Avg_R', 'Codon Avg_R (global)'),
            ('AA_Avg_R', 'AA Avg_R (global)')
        ]
        colors = [COLORS['blue'], COLORS['red'], COLORS['orange'], COLORS['green']]
        for ax_idx, (key, title) in enumerate(metrics):
            ax = axes[ax_idx // 3, ax_idx % 3]
            vals = summary_results[key]
            bars = ax.bar(summary_results['Variant'], vals, color=colors[:len(vals)], edgecolor='black', linewidth=1.2)
            ax.set_ylabel(title)
            ax.set_title(title)
            ax.set_ylim(0, 1.05)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02, f'{val:.3f}', ha='center', va='bottom', fontsize=8)
            ax.grid(axis='y', alpha=0.3)
        plt.suptitle('Component-wise Ablation Study (100 epochs)', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'{ablation_dir}/ablation_study_summary.svg', format='svg')
        plt.close()
        print(f"📊 Ablation plot saved to {ablation_dir}/ablation_study_summary.svg")

    return summary_results

# ==================== Comparison Experiment ====================
def run_comparison_experiment(save_dir='./'):
    print("\n" + "="*70)
    print("🔬 Full comparison experiment (loading best model)")
    print("="*70)

    unique_codons = list(codon_to_group.keys())
    group_ids = np.array([codon_to_group[c] for c in unique_codons])
    aa_list_ordered = aa_list
    aa_props = np.array([aa_to_props[aa].numpy() for aa in aa_list])
    encodings = {}

    # One-hot
    enc = OneHotEncoder(sparse_output=False)
    onehot_aa = enc.fit_transform(np.array(aa_list_ordered).reshape(-1,1))
    onehot_codon = np.array([onehot_aa[aa_list_ordered.index(codon_to_aa[codon])] for codon in unique_codons])
    encodings['One-hot'] = onehot_codon

    # BLOSUM62
    try:
        from scoring_matrices import ScoringMatrix
        blosum62 = ScoringMatrix.from_name("BLOSUM62")
        blosum_codon = []
        for codon in unique_codons:
            aa1 = aa3_to_1[codon_to_aa[codon]]
            row = [blosum62[aa1, other] if (aa1, other) in blosum62 else blosum62[other, aa1] for other in all_aa1]
            blosum_codon.append(row)
        encodings['BLOSUM62'] = np.array(blosum_codon)
    except:
        print("⚠️ BLOSUM62 not available, using random substitute")
        encodings['BLOSUM62'] = np.random.randn(len(unique_codons), 20)

    # Random Init
    class RandomEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb1 = nn.Embedding(4, 32)
            self.emb2 = nn.Embedding(4, 32)
            self.emb3 = nn.Embedding(4, 32)
            self.fc = nn.Linear(32*3, 64)
        def forward(self, x):
            e1 = self.emb1(x[:,0]); e2 = self.emb2(x[:,1]); e3 = self.emb3(x[:,2])
            return self.fc(torch.cat([e1,e2,e3], dim=1)), None
    random_model = RandomEncoder().to(DEVICE)
    codon_tensors = torch.tensor([[BASE_TO_ID[ch] for ch in c] for c in unique_codons], dtype=torch.long).to(DEVICE)
    with torch.no_grad():
        random_emb, _ = random_model(codon_tensors)
        random_emb = random_emb.cpu().numpy()
    encodings['Random Init'] = random_emb

    # Ours (load best model)
    final_model = CodonEncoder(use_outer=True, dropout_rate=BEST_PARAMS.get('dropout_rate', 0.0)).to(DEVICE)
    try:
        checkpoint = torch.load('codon_encoder_best.pth', map_location=DEVICE)
        final_model.load_state_dict(checkpoint['model_state_dict'])
        print("✅ Loaded best model weights successfully")
        with torch.no_grad():
            ours_emb, _ = final_model(codon_tensors)
            ours_emb = ours_emb.cpu().numpy()
        encodings['Ours (CodonEncoder)'] = ours_emb
    except:
        print("⚠️ Best model not found, skipping")
        encodings['Ours (CodonEncoder)'] = None

    # BLOSUM matrix for EAS
    blosum_norm = None
    try:
        from scoring_matrices import ScoringMatrix
        blosum62 = ScoringMatrix.from_name("BLOSUM62")
        aa1_list = [aa3_to_1[aa] for aa in aa_list_ordered]
        blosum_raw = np.zeros((20,20))
        for i, aa1_i in enumerate(aa1_list):
            for j, aa1_j in enumerate(aa1_list):
                try:
                    blosum_raw[i,j] = blosum62[aa1_i, aa1_j]
                except:
                    blosum_raw[i,j] = blosum62[aa1_j, aa1_i]
        blosum_norm = (blosum_raw - blosum_raw.min()) / (blosum_raw.max() - blosum_raw.min() + 1e-8)
    except:
        blosum_norm = get_blosum62_manual()
        blosum_norm = (blosum_norm - blosum_norm.min()) / (blosum_norm.max() - blosum_norm.min() + 1e-8)

    results_summary = {}
    for name, emb in encodings.items():
        if emb is None:
            continue
        print(f"   Evaluating {name}...")

        # Codon KNN (LOO)
        knn = KNeighborsClassifier(n_neighbors=3)
        loo = LeaveOneOut()
        y_true, y_pred = [], []
        for train_idx, test_idx in loo.split(emb):
            knn.fit(emb[train_idx], group_ids[train_idx])
            y_pred.append(knn.predict(emb[test_idx])[0])
            y_true.append(group_ids[test_idx][0])
        codon_knn = accuracy_score(y_true, y_pred)

        # AA embedding
        aa_emb = np.array([
            np.mean(emb[[i for i, c in enumerate(unique_codons) if codon_to_aa[c] == aa]], axis=0)
            for aa in aa_list_ordered
        ])

        # AA KNN (LOO)
        knn_aa = KNeighborsClassifier(n_neighbors=3)
        loo_aa = LeaveOneOut()
        y_true_aa, y_pred_aa = [], []
        aa_labels = np.arange(20)
        for train_idx, test_idx in loo_aa.split(aa_emb):
            knn_aa.fit(aa_emb[train_idx], aa_labels[train_idx])
            y_pred_aa.append(knn_aa.predict(aa_emb[test_idx])[0])
            y_true_aa.append(aa_labels[test_idx][0])
        aa_knn = accuracy_score(y_true_aa, y_pred_aa)

        # AA PAS (global)
        dist_pred_aa = pairwise_distances(aa_emb, metric='cosine')
        dist_real_aa = pairwise_distances(aa_props, metric='cosine')
        triu = np.triu_indices_from(dist_real_aa, k=1)
        p = dist_pred_aa[triu[0], triu[1]]
        r = dist_real_aa[triu[0], triu[1]]
        aa_pas = pearsonr(p, r)[0] if np.std(p)>0 and np.std(r)>0 else 0.0
        aa_pas = max(0, aa_pas)

        # AA EAS (global)
        aa_eas = 0.0
        if blosum_norm is not None:
            sim_ours_aa = 1 - dist_pred_aa
            aa_eas = pearsonr(sim_ours_aa[triu[0], triu[1]], blosum_norm[triu[0], triu[1]])[0]
            if np.isnan(aa_eas):
                aa_eas = 0.0
            aa_eas = max(0, aa_eas)

        # AA Avg_R (global)
        r_list_aa = []
        for i in range(9):
            lr_aa = LinearRegression()
            lr_aa.fit(aa_emb, aa_props[:, i])
            pred_aa = lr_aa.predict(aa_emb)
            r, _ = pearsonr(pred_aa, aa_props[:, i])
            r_list_aa.append(r if not np.isnan(r) else 0.0)
        aa_avg_r = np.mean(r_list_aa)

        results_summary[name] = {
            'Codon_KNN': codon_knn,
            'AA_KNN': aa_knn,
            'AA_PAS': aa_pas,
            'AA_EAS': aa_eas,
            'AA_Avg_R': aa_avg_r,
        }
        print(f"      Codon_KNN={codon_knn:.4f}, AA_PAS={aa_pas:.4f}, AA_EAS={aa_eas:.4f}")

    # Plot comparison
    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    metrics = ['Codon_KNN', 'AA_KNN', 'AA_PAS', 'AA_EAS', 'AA_Avg_R']
    titles = ['Codon KNN (LOO)', 'AA KNN (LOO)', 'AA PAS (global)', 'AA EAS (global)', 'AA Avg_R (global)']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    for ax_idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[ax_idx]
        names = list(results_summary.keys())
        values = [results_summary[name][metric] for name in names]
        bars = ax.bar(names, values, color=colors[:len(names)], edgecolor='black', linewidth=1.2)
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02, f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        ax.tick_params(axis='x', rotation=45, labelsize=8)
        ax.grid(axis='y', alpha=0.3)

    plt.suptitle('Comprehensive Comparison (Ours from best model)', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/comprehensive_comparison.svg', format='svg')
    plt.close()
    print("📊 19. comprehensive_comparison.svg (comprehensive comparison)")

    pd.DataFrame(results_summary).T.to_csv(f'{save_dir}/comparison_results.csv')
    print(f"📄 Comparison results saved to {save_dir}/comparison_results.csv")

    return results_summary

# ==================== Main ====================
def main():
    print(f"📊 Dataset size: {len(dataset)} samples")

    best_params = BEST_PARAMS
    print(f"\n📋 Using best parameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    # ----- Final training (300 epochs) -----
    print(f"\n🔧 Starting final training ({FINAL_TRAIN_EPOCHS} epochs)...")
    model = CodonEncoder(use_outer=True, dropout_rate=best_params.get('dropout_rate', 0.0)).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=best_params['lr'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINAL_TRAIN_EPOCHS, eta_min=1e-6)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    loss_history = []
    best_codon_knn = -1.0
    best_model_state = None
    best_epoch = -1
    best_metrics = None

    for epoch in tqdm(range(FINAL_TRAIN_EPOCHS), desc="Training"):
        model.train()
        epoch_loss = 0
        for batch_codons, batch_groups, batch_props in dataloader:
            batch_codons = batch_codons.to(DEVICE)
            batch_groups = batch_groups.to(DEVICE)
            batch_props = batch_props.to(DEVICE)
            optimizer.zero_grad()
            embeddings, props_pred = model(batch_codons)
            loss = joint_loss(embeddings, props_pred, batch_groups, batch_props,
                              temp=best_params['temp'],
                              lambda_reg=best_params['lambda_reg'],
                              lambda_pca=best_params['lambda_pca'])
            if torch.isnan(loss):
                print("❌ Training produced NaN")
                return
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        epoch_loss = epoch_loss / len(dataloader)
        loss_history.append(epoch_loss)

        # Validate every 20 epochs
        if (epoch + 1) % 20 == 0 or epoch == FINAL_TRAIN_EPOCHS - 1:
            model.eval()
            eval_results, _, _, _, _ = evaluate_full_mixed(model, DEVICE)
            if eval_results is None:
                continue
            knn_val = eval_results['Codon_KNN']
            if knn_val > best_codon_knn:
                best_codon_knn = knn_val
                best_model_state = model.state_dict().copy()
                best_epoch = epoch
                best_metrics = eval_results
                print(f"   🏆 Epoch {epoch}: Codon_KNN={knn_val:.4f}")

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n✅ Loaded best model (Epoch {best_epoch}, Codon_KNN={best_codon_knn:.4f})")
        results = best_metrics
    else:
        results, _, _, _, _ = evaluate_full_mixed(model, DEVICE)
        if results is None:
            print("❌ Evaluation failed")
            return

    # Final evaluation
    results, embeddings, group_ids, aa_names, unique_codons = evaluate_full_mixed(model, DEVICE)
    if results is None:
        return

    print("\n" + "="*70)
    print("📊 Embedding quality evaluation (KNN with LOO, others global)")
    print("="*70)
    print(f"Codon-level:")
    print(f"  KNN (LOO):    {results['Codon_KNN']:.4f}")
    print(f"  Avg_R:         {results['Codon_Avg_R']:.4f}")
    print(f"  RMSE:          {results['Codon_RMSE']:.4f}")
    print(f"  Intra/Inter:   {results['Intra_Inter_Ratio']:.4f}")
    print(f"  PC1-Hydrophobicity: {results['PC1_Hydrophobicity_Corr']:.4f}")
    print(f"AA-level:")
    print(f"  KNN (LOO):    {results['AA_KNN']:.4f}")
    print(f"  PAS (global):    {results['AA_PAS']:.4f}")
    print(f"  EAS (global):    {results['AA_EAS']:.4f}")
    print(f"  Avg_R (global):  {results['AA_Avg_R']:.4f}")
    print("="*70)

    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'best_params': best_params,
        'final_metrics': results,
        'best_epoch': best_epoch,
        'best_codon_knn': best_codon_knn
    }, 'codon_encoder_best.pth')
    print("\n✅ Model saved to codon_encoder_best.pth")

    # Save embeddings
    codon_tensors = torch.tensor([[BASE_TO_ID[ch] for ch in c] for c in unique_codons], dtype=torch.long).to(DEVICE)
    with torch.no_grad():
        emb, _ = model(codon_tensors)
        emb = emb.cpu().numpy()
    np.save('codon_embeddings.npy', emb)
    pd.DataFrame(emb, index=unique_codons, columns=[f'dim_{i}' for i in range(64)]).to_csv('codon_embeddings.csv')
    print("✅ Embeddings saved")

    # ----- Generate all 21 plots -----
    print("\n📊 Generating all plots...")
    plot_loss_curve(loss_history)
    plot_tsne(embeddings, group_ids, aa_names)
    plot_tsne_with_ellipses(embeddings, group_ids, aa_names)
    plot_benchmark(unique_codons, embeddings)
    aa_emb_ours = np.array([np.mean(embeddings[[i for i,c in enumerate(unique_codons) if codon_to_aa[c]==aa]], axis=0) for aa in aa_list])
    plot_benchmark_aa_level(unique_codons, embeddings, aa_emb_ours)
    plot_pas(aa_emb_ours)
    plot_position_sensitivity(model, DEVICE, unique_codons)
    plot_base_embedding_similarity(model)
    plot_position_interaction(embeddings, unique_codons)
    plot_regression_scatter(model, DEVICE, unique_codons)
    plot_confusion_matrix(embeddings, group_ids)
    plot_tsne_gradients(embeddings, unique_codons)
    props_true_all = np.array([codon_to_props[c].numpy() for c in unique_codons])
    plot_pc1_correlations(embeddings, props_true_all)
    plot_pc123_correlations(embeddings, props_true_all)
    props_true_aa = np.array([aa_to_props[aa].numpy() for aa in aa_list])
    plot_property_correlation_matrix(props_true_aa)
    plot_codon_trajectories(embeddings, unique_codons)
    plot_physicochemical_landscape(embeddings, props_true_all)
    plot_model_vs_blosum_matrix(aa_emb_ours)
    plot_mutation_distance_landscape(aa_emb_ours)
    generate_mutation_distance_table(aa_emb_ours, save_dir='./')
    plot_aa_substitution_network(aa_emb_ours, threshold=0.4)
    for aa in ['Arg','Leu','Gly','Glu']:
        query_evolutionary_substitutions(aa, aa_emb_ours, top_k=8, save_dir='./')
    plot_prediction_errors(model, DEVICE, unique_codons, save_dir='./')
    compare_predictions_with_true(model, DEVICE, unique_codons, n_repeats=5, save_dir='./')

    # ----- Ablation study (100 epochs) -----
    run_ablation_study(best_params)

    # ----- Comparison experiment (load best model) -----
    run_comparison_experiment()

    print("\n🎉 All done! Generated 21 SVG plots.")

if __name__ == "__main__":
    main()
