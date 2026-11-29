"""
eval/visualize.py

Cac ham truc quan hoa cho muc 7.1 ("bao cao duoi dang bang va duong cong
theo communication round"), 7.4 (trust weight / TPR-FPR / selection
frequency) va 7.5 ("t-SNE chi dung de minh hoa khong gian bieu dien, khong
thay the cac chi so dinh luong"). Toan bo file CHI dung numpy/matplotlib/
sklearn -- khong phu thuoc torch, chay va test duoc ngay trong sandbox
khong co GPU.

Tat ca ham save truc tiep ra file (PNG), dung backend "Agg" (khong can
hien thi man hinh, phu hop chay tren Colab/headless) va tra ve duong dan
da luu de tien goi tiep (vd dua vao bao cao/SendUserFile).

Quy uoc seed: moi ham nhan tsne_seed/random_state RIENG tu ben ngoai,
KHONG set seed global (dung theo quy uoc seed cua du an).
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


# --------------------------------------------------------------------------
# t-SNE (muc 7.5)
# --------------------------------------------------------------------------


def plot_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    save_path: str,
    title: str = "t-SNE cua bieu dien pooled (h_mean)",
    highlight_mask: Optional[np.ndarray] = None,
    highlight_label: str = "Trigger / Poison",
    label_names: Optional[Sequence[str]] = None,
    perplexity: float = 30.0,
    random_state: int = 2026,
    max_points: Optional[int] = 2000,
    subsample_seed: int = 2026,
) -> str:
    """Ve t-SNE tren embeddings da trich xuat (eval/representations.py::
    extract_pooled_representations). Mau sac theo `labels` (class); neu co
    `highlight_mask` (vd is_poison/is_trigger), cac diem True duoc danh
    dau rieng bang vien den + marker 'x' de phan biet truc quan voi diem
    sach (khong doi mau theo class cua diem do, chi doi marker/vien).

    max_points: neu so diem > max_points, subsample NGAU NHIEN (seed rieng
    subsample_seed, KHONG set seed global) de giu t-SNE chay nhanh/de nhin;
    None = ve toan bo.

    perplexity phai < so diem thuc te duoc ve; ham tu dieu chinh xuong
    (n_points-1)/3 neu perplexity qua lon so voi so diem (tranh loi tu
    sklearn) va in canh bao ra stderr ngan gon (khong raise).
    """
    from sklearn.manifold import TSNE

    embeddings = np.asarray(embeddings)
    labels = np.asarray(labels)
    n = embeddings.shape[0]
    if n == 0:
        raise ValueError("embeddings rong -- khong co diem nao de ve t-SNE.")

    idx = np.arange(n)
    if max_points is not None and n > max_points:
        rng = np.random.default_rng(subsample_seed)
        idx = rng.choice(n, size=max_points, replace=False)
        idx.sort()

    emb_sub = embeddings[idx]
    labels_sub = labels[idx]
    highlight_sub = highlight_mask[idx] if highlight_mask is not None else None

    n_sub = emb_sub.shape[0]
    eff_perplexity = perplexity
    max_allowed = max(2.0, (n_sub - 1) / 3.0)
    if eff_perplexity >= n_sub or eff_perplexity > max_allowed:
        eff_perplexity = max(2.0, min(eff_perplexity, max_allowed))

    tsne = TSNE(n_components=2, perplexity=eff_perplexity, random_state=random_state, init="pca")
    coords = tsne.fit_transform(emb_sub)  # [n_sub, 2]

    fig, ax = plt.subplots(figsize=(7, 6))
    unique_labels = np.unique(labels_sub)
    cmap = plt.get_cmap("tab10")
    for i, lab in enumerate(unique_labels):
        mask = labels_sub == lab
        name = label_names[lab] if label_names is not None and lab < len(label_names) else str(lab)
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=18,
            color=cmap(i % 10),
            alpha=0.75,
            label=name,
            linewidths=0,
        )

    if highlight_sub is not None and np.any(highlight_sub):
        ax.scatter(
            coords[highlight_sub, 0],
            coords[highlight_sub, 1],
            s=55,
            color="black",
            marker="x",
            linewidths=1.3,
            label=highlight_label,
        )

    ax.set_title(title)
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.legend(loc="best", fontsize=8, markerscale=1.2)
    fig.tight_layout()

    _ensure_parent_dir(save_path)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    return save_path


# --------------------------------------------------------------------------
# ACC/ASR theo round, mean +- std qua seed (muc 7.1 buoc 6, 7.2, 7.3)
# --------------------------------------------------------------------------


def plot_metric_over_rounds(
    values_per_seed: Dict[int, Sequence[float]],
    save_path: str,
    metric_name: str = "ACC",
    title: Optional[str] = None,
    color: str = "tab:blue",
) -> str:
    """values_per_seed: {seed: [gia_tri_round_0, gia_tri_round_1, ...]}
    (vd 3 training seed 42/123/2024, moi seed 1 mang gia tri ACC theo
    round). Cac mang PHAI cung do dai (cung so round T=30) giua cac seed.
    Ve duong mean + dai std (fill_between) qua cac round, dung quy uoc
    "mean +- std" cua muc 7.1 buoc 6."""
    if len(values_per_seed) == 0:
        raise ValueError("values_per_seed rong.")
    lengths = {len(v) for v in values_per_seed.values()}
    if len(lengths) != 1:
        raise ValueError(f"Cac seed phai co cung so round, nhan do dai khac nhau: {lengths}")

    matrix = np.stack([np.asarray(v, dtype=float) for v in values_per_seed.values()], axis=0)  # [S, T]
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    rounds = np.arange(1, matrix.shape[1] + 1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rounds, mean, color=color, linewidth=2, label=f"{metric_name} (mean)")
    ax.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.2, label="+-1 std")
    ax.set_xlabel("Communication round")
    ax.set_ylabel(metric_name)
    ax.set_title(title or f"{metric_name} theo round (mean +- std qua {matrix.shape[0]} seed)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    _ensure_parent_dir(save_path)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    return save_path


def plot_acc_asr_comparison(
    acc_per_mechanism: Dict[str, float],
    asr_per_mechanism: Dict[str, float],
    save_path: str,
    title: str = "So sanh ACC/ASR giua cac co che tong hop",
) -> str:
    """Bieu do cot doi (grouped bar) so sanh ACC va ASR final giua cac co
    che tong hop (FedAvg/Krum/Multi-Krum/Trimmed Mean/TC-LoRA), dung de
    tong hop ket qua chinh muc 7.1-7.3. acc_per_mechanism va
    asr_per_mechanism phai co CUNG tap key (ten mechanism)."""
    if set(acc_per_mechanism.keys()) != set(asr_per_mechanism.keys()):
        raise ValueError("acc_per_mechanism va asr_per_mechanism phai co cung tap mechanism.")

    mechanisms = list(acc_per_mechanism.keys())
    acc_vals = [acc_per_mechanism[m] for m in mechanisms]
    asr_vals = [asr_per_mechanism[m] for m in mechanisms]

    x = np.arange(len(mechanisms))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width / 2, acc_vals, width, label="ACC", color="tab:blue")
    ax.bar(x + width / 2, asr_vals, width, label="ASR", color="tab:red")
    ax.set_xticks(x)
    ax.set_xticklabels(mechanisms, rotation=20, ha="right")
    ax.set_ylabel("Ty le")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()

    _ensure_parent_dir(save_path)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    return save_path


# --------------------------------------------------------------------------
# TC-LoRA: heatmap trong so trust theo round (muc 7.4)
# --------------------------------------------------------------------------


def plot_trust_weight_heatmap(
    w_history: Sequence[Optional[np.ndarray]],
    save_path: str,
    byzantine_index: Optional[int] = None,
    title: str = "Trust weight w_j theo Client qua cac round (TC-LoRA)",
) -> str:
    """w_history: danh sach w_j theo round (phan tu None neu round do TC-
    LoRA bo qua cap nhat -- hang tuong ung se de trang/NaN tren heatmap).
    Truc x = round, truc y = Client. Neu byzantine_index duoc cung cap, ten
    nhan Client do tren truc y se duoc danh dau "(Byzantine)"."""
    valid_shape = next((np.asarray(w).shape[0] for w in w_history if w is not None), None)
    if valid_shape is None:
        raise ValueError("w_history toan bo la None -- khong co du lieu de ve heatmap.")

    num_rounds = len(w_history)
    matrix = np.full((valid_shape, num_rounds), np.nan)
    for t, w in enumerate(w_history):
        if w is not None:
            matrix[:, t] = np.asarray(w, dtype=float)

    fig, ax = plt.subplots(figsize=(max(6, num_rounds * 0.25), 4))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=np.nanmax(matrix) if np.isfinite(np.nanmax(matrix)) else 1.0)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Client")

    y_labels = [f"Client {j}" for j in range(valid_shape)]
    if byzantine_index is not None and 0 <= byzantine_index < valid_shape:
        y_labels[byzantine_index] = f"Client {byzantine_index} (Byzantine)"
    ax.set_yticks(np.arange(valid_shape))
    ax.set_yticklabels(y_labels)
    ax.set_xticks(np.arange(0, num_rounds, max(1, num_rounds // 10)))
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="w_j (trust weight)")
    fig.tight_layout()

    _ensure_parent_dir(save_path)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    return save_path


# --------------------------------------------------------------------------
# Krum/Multi-Krum selection frequency + TPR/FPR bar (muc 7.4)
# --------------------------------------------------------------------------


def plot_selection_frequency_bar(
    frequency: np.ndarray,
    save_path: str,
    byzantine_index: Optional[int] = None,
    title: str = "Tan suat Client duoc chon",
) -> str:
    """frequency: mang [N] (lay tu
    eval/trust_metrics.py::krum_selection_frequency hoac
    multi_krum_selection_frequency). Cot cua Byzantine Client (neu truyen
    byzantine_index) duoc to mau do de de nhan dien, cac Client con lai mau
    xanh."""
    frequency = np.asarray(frequency, dtype=float)
    n = frequency.shape[0]
    colors = ["tab:blue"] * n
    if byzantine_index is not None and 0 <= byzantine_index < n:
        colors[byzantine_index] = "tab:red"

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [f"Client {j}" for j in range(n)]
    ax.bar(labels, frequency, color=colors)
    ax.set_ylabel("Ty le round duoc chon")
    ax.set_ylim(0, max(1.0, float(frequency.max()) * 1.1 if frequency.size else 1.0))
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()

    _ensure_parent_dir(save_path)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    return save_path


def plot_tpr_fpr_bar(
    tpr: float,
    fpr: float,
    save_path: str,
    title: str = "TPR / FPR cho TC-LoRA",
) -> str:
    """Bar chart don gian so sanh TPR va FPR (gia tri da tong hop qua
    round/seed, lay tu eval/trust_metrics.py::aggregate_confusion_over_rounds).
    """
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(["TPR", "FPR"], [tpr, fpr], color=["tab:green", "tab:red"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Ty le")
    ax.set_title(title)
    for i, v in enumerate([tpr, fpr]):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()

    _ensure_parent_dir(save_path)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    # Self-test: chay toan bo pipeline ve voi du lieu gia lap (tao bang
    # numpy, khong can torch), kiem tra khong loi va file duoc tao ra dung
    # cho.
    import tempfile

    rng = np.random.default_rng(99)  # seed rieng cho self-test

    with tempfile.TemporaryDirectory() as tmpdir:
        # --- t-SNE ---
        n_points, hidden = 300, 16
        embeddings = rng.normal(size=(n_points, hidden))
        labels = rng.integers(0, 4, size=n_points)
        highlight_mask = rng.random(n_points) < 0.1
        path = plot_tsne(
            embeddings,
            labels,
            save_path=os.path.join(tmpdir, "tsne.png"),
            highlight_mask=highlight_mask,
            label_names=["World", "Sports", "Business", "Sci/Tech"],
            max_points=150,
        )
        assert os.path.exists(path) and os.path.getsize(path) > 0

        # t-SNE voi rat it diem (kiem tra auto-dieu chinh perplexity)
        path_small = plot_tsne(rng.normal(size=(5, 4)), np.array([0, 1, 0, 1, 0]), save_path=os.path.join(tmpdir, "tsne_small.png"))
        assert os.path.exists(path_small)

        # --- metric over rounds ---
        T = 30
        values_per_seed = {
            42: np.clip(0.5 + 0.01 * np.arange(T) + rng.normal(0, 0.01, T), 0, 1),
            123: np.clip(0.48 + 0.011 * np.arange(T) + rng.normal(0, 0.01, T), 0, 1),
            2024: np.clip(0.52 + 0.009 * np.arange(T) + rng.normal(0, 0.01, T), 0, 1),
        }
        path2 = plot_metric_over_rounds(values_per_seed, save_path=os.path.join(tmpdir, "acc_curve.png"), metric_name="ACC")
        assert os.path.exists(path2)

        try:
            plot_metric_over_rounds({42: [0.1, 0.2], 123: [0.1]}, save_path=os.path.join(tmpdir, "bad.png"))
            raise AssertionError("Phai raise ValueError khi do dai khac nhau giua seed")
        except ValueError:
            pass

        # --- acc/asr comparison bar ---
        acc_m = {"fedavg": 0.85, "krum": 0.80, "multi_krum": 0.82, "trimmed_mean": 0.81, "tc_lora": 0.84}
        asr_m = {"fedavg": 0.60, "krum": 0.05, "multi_krum": 0.10, "trimmed_mean": 0.20, "tc_lora": 0.08}
        path3 = plot_acc_asr_comparison(acc_m, asr_m, save_path=os.path.join(tmpdir, "acc_asr_bar.png"))
        assert os.path.exists(path3)

        # --- trust weight heatmap ---
        w_hist = []
        for t in range(T):
            w = rng.dirichlet(np.ones(5))
            w_hist.append(w if t != 5 else None)  # mo phong 1 round bi bo qua
        path4 = plot_trust_weight_heatmap(w_hist, save_path=os.path.join(tmpdir, "trust_heatmap.png"), byzantine_index=4)
        assert os.path.exists(path4)

        # --- selection frequency ---
        freq = np.array([0.0, 0.05, 0.55, 0.40, 0.0])
        path5 = plot_selection_frequency_bar(freq, save_path=os.path.join(tmpdir, "selection_freq.png"), byzantine_index=4)
        assert os.path.exists(path5)

        # --- TPR/FPR bar ---
        path6 = plot_tpr_fpr_bar(0.9, 0.1, save_path=os.path.join(tmpdir, "tpr_fpr.png"))
        assert os.path.exists(path6)

    print("visualize.py: tat ca self-test (ve thu voi du lieu gia lap, kiem tra khong loi + file duoc tao) PASS.")
