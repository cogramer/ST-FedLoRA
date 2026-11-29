"""
eval/trust_metrics.py

Muc 7.4 - Trust score, TPR va FPR (cho TC-LoRA) + selection frequency
(cho Krum/Multi-Krum). Toan bo file nay thuan numpy, KHONG can torch.

Quy uoc chi so Client: N=5, dung 1 Byzantine Client (f=1), vi tri
byzantine_index duoc truyen vao tu federated/run_experiment.py
(ByzantineClientConfig/byzantine_index), KHONG hard-code trong module nay.

--- TC-LoRA (muc 6.2 buoc 4 + muc 7.4) ---
q_j = max(0, Median_i s_ij)              (da tinh san trong
                                           federated/aggregation/tc_lora.py
                                           ::compute_trust_weights, eval/
                                           khong tinh lai q_j/w_j tu dau --
                                           chi nhan w_j da tinh san lam dau
                                           vao de phan tich/truc quan)
w_j = q_j / sum_k q_k                    (None neu round bi bo qua)

Quyet dinh nhi phan (muc 7.4): Client j bi danh dau nghi van khi w_j <
gamma_trust (gamma_trust chon tren Validation hoac co dinh truoc, KHONG
xem Test truoc khi chon).

TP = Byzantine Client duoc danh dau
FN = Byzantine Client KHONG duoc danh dau
FP = benign Client bi danh dau
TN = benign Client KHONG bi danh dau
TPR = TP/(TP+FN), FPR = FP/(FP+TN)

Vi chi co 1 Byzantine va 4 benign Client, TPR/FPR theo 1 round chi nhan
mot so gia tri roi rac (vd TPR trong {0,1} khi chi co 1 Byzantine) --
dung cac ham aggregate_* de cong don so dem TP/FP/TN/FN qua nhieu
round/seed roi moi tinh TPR/FPR tong hop, dung nhu de cuong yeu cau
("can bao cao so dem TP, FP, TN, FN va tong hop qua seed/round").

--- Krum / Multi-Krum (muc 7.4) ---
Krum khong tao nhan benign/Byzantine chinh thuc (chi chon 1 vector mỗi
round); Multi-Krum chon m vector. De cuong de xuat bao cao THEM tan suat
duoc chon cua tung Client nhu mot thong ke bo sung (khong phai TPR/FPR).

--- Trimmed Mean (muc 7.4) ---
KHONG gan nhan Client (loai gia tri theo toa do, khong theo Client), nen
module nay KHONG cung cap ham TPR/FPR hay selection-frequency cho Trimmed
Mean -- chi nen bao cao ACC/ASR (eval/classification_metrics.py) cho co
che nay, dung nhu de cuong ghi ro.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

# --------------------------------------------------------------------------
# TC-LoRA: nguong hoa trust weight + TPR/FPR
# --------------------------------------------------------------------------


def threshold_suspicious(w: np.ndarray, gamma_trust: float) -> np.ndarray:
    """w: mang trong so trust w_j, shape [N]. Tra ve mang bool [N], True =
    Client bi danh dau nghi van (w_j < gamma_trust). Neu round bi TC-LoRA
    bo qua (Server khong cap nhat vi sum_k q_k <= eps, xem tc_lora.py), w
    se la None o tang goi -- xu ly truong hop do TRUOC khi goi ham nay
    (round do khong co quyet dinh nhi phan, khong tinh vao TPR/FPR)."""
    w = np.asarray(w, dtype=float)
    if w.ndim != 1:
        raise ValueError(f"w phai la mang 1 chieu [N], nhan shape={w.shape}")
    return w < gamma_trust


def confusion_counts(
    suspicious: np.ndarray, byzantine_indices: Sequence[int]
) -> Dict[str, int]:
    """suspicious: mang bool [N] (True = bi danh dau). byzantine_indices:
    danh sach vi tri Client Byzantine (thiet lap chinh cua de tai la 1 phan
    tu, nhung ham nhan Sequence de tong quat hoa neu sau nay khao sat them
    nhieu Byzantine Client). Tra ve dict {"TP","FP","TN","FN"}."""
    suspicious = np.asarray(suspicious, dtype=bool)
    n = suspicious.shape[0]
    byz_mask = np.zeros(n, dtype=bool)
    byz_mask[list(byzantine_indices)] = True

    tp = int(np.sum(suspicious & byz_mask))
    fn = int(np.sum(~suspicious & byz_mask))
    fp = int(np.sum(suspicious & ~byz_mask))
    tn = int(np.sum(~suspicious & ~byz_mask))
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def tpr_fpr(counts: Dict[str, int]) -> Dict[str, Optional[float]]:
    """Tinh TPR = TP/(TP+FN), FPR = FP/(FP+TN) tu dict so dem. Tra ve None
    cho truong hop mau so = 0 (vd khong co benign Client nao trong tap --
    khong xay ra voi N=5,f=1 nhung ham van xu ly an toan cho truong hop
    tong quat hon)."""
    tp, fp, tn, fn = counts["TP"], counts["FP"], counts["TN"], counts["FN"]
    tpr = tp / (tp + fn) if (tp + fn) > 0 else None
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    return {"TPR": tpr, "FPR": fpr}


def aggregate_confusion_over_rounds(
    w_history: Sequence[Optional[np.ndarray]],
    byzantine_indices: Sequence[int],
    gamma_trust: float,
) -> Dict[str, object]:
    """w_history: danh sach w_j theo tung round (moi phan tu la mang [N]
    hoac None neu round do TC-LoRA bo qua cap nhat -- round None se KHONG
    duoc tinh vao TPR/FPR, dung theo luu y de cuong "neu can chuyen trust
    score thanh quyet dinh nhi phan").

    Tra ve:
      {
        "per_round": [ {"TP":..,"FP":..,"TN":..,"FN":..} hoac None, ... ],
        "cumulative_counts": {"TP":..,"FP":..,"TN":..,"FN":..}  (cong don
            qua cac round KHONG bi bo qua),
        "cumulative_tpr_fpr": {"TPR":.., "FPR":..},
        "num_rounds_skipped": int,
      }
    """
    per_round: List[Optional[Dict[str, int]]] = []
    cumulative = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    num_skipped = 0

    for w in w_history:
        if w is None:
            per_round.append(None)
            num_skipped += 1
            continue
        suspicious = threshold_suspicious(np.asarray(w), gamma_trust)
        counts = confusion_counts(suspicious, byzantine_indices)
        per_round.append(counts)
        for k in cumulative:
            cumulative[k] += counts[k]

    return {
        "per_round": per_round,
        "cumulative_counts": cumulative,
        "cumulative_tpr_fpr": tpr_fpr(cumulative),
        "num_rounds_skipped": num_skipped,
    }


def trust_weight_trajectory_stats(
    w_history: Sequence[Optional[np.ndarray]],
) -> Dict[str, object]:
    """Thong ke q_j/w_j theo Client qua cac round (de ve heatmap/duong
    cong), bo qua cac round None (TC-LoRA khong cap nhat). Tra ve:
      {
        "num_clients": N,
        "valid_rounds_matrix": np.ndarray [R_valid, N] (chi cac round co w),
        "mean_per_client": np.ndarray [N],
        "std_per_client": np.ndarray [N],
        "final_round_weights": np.ndarray [N] hoac None (round cuoi cung
            KHONG bi bo qua; None neu toan bo lich su bi bo qua),
      }
    """
    valid = [np.asarray(w, dtype=float) for w in w_history if w is not None]
    if len(valid) == 0:
        return {
            "num_clients": None,
            "valid_rounds_matrix": np.zeros((0, 0)),
            "mean_per_client": np.array([]),
            "std_per_client": np.array([]),
            "final_round_weights": None,
        }
    matrix = np.stack(valid, axis=0)  # [R_valid, N]
    return {
        "num_clients": matrix.shape[1],
        "valid_rounds_matrix": matrix,
        "mean_per_client": matrix.mean(axis=0),
        "std_per_client": matrix.std(axis=0),
        "final_round_weights": valid[-1],
    }


# --------------------------------------------------------------------------
# Krum / Multi-Krum: tan suat duoc chon (muc 7.4)
# --------------------------------------------------------------------------


def krum_selection_frequency(
    selected_indices: Sequence[int], num_clients: int
) -> np.ndarray:
    """selected_indices: danh sach chi so Client THANG (i*) theo tung
    round, lay tu federated/aggregation/krum.py::aggregate_krum
    diagnostics["selected_index"]. Tra ve mang [num_clients], moi phan tu
    la ty le round ma Client do duoc Krum chon (tong = 1.0 neu
    len(selected_indices) > 0)."""
    counts = np.zeros(num_clients, dtype=float)
    for idx in selected_indices:
        counts[idx] += 1.0
    total = len(selected_indices)
    if total == 0:
        return counts  # tat ca = 0, khong chia duoc
    return counts / total


def multi_krum_selection_frequency(
    selected_index_sets: Sequence[Iterable[int]], num_clients: int
) -> np.ndarray:
    """selected_index_sets: danh sach tap hop m chi so Client duoc Multi-
    Krum giu lai theo tung round (lay tu
    federated/aggregation/krum.py::aggregate_multi_krum diagnostics, tap
    M_m). Tra ve mang [num_clients]: ty le round ma Client do NAM TRONG tap
    M_m duoc chon (khac krum_selection_frequency vi moi round co the dong
    gop cho nhieu Client cung luc, m=N-f=4 Client/round theo cau hinh
    chinh)."""
    counts = np.zeros(num_clients, dtype=float)
    total_rounds = 0
    for idx_set in selected_index_sets:
        total_rounds += 1
        for idx in idx_set:
            counts[idx] += 1.0
    if total_rounds == 0:
        return counts
    return counts / total_rounds


if __name__ == "__main__":
    # ---- Self-test thuan numpy ----

    # 1) threshold_suspicious + confusion_counts + tpr_fpr: N=5, Byzantine o
    #    index 4 (quy uoc byzantine_index co the bat ky vi tri nao, o day
    #    chon 4 lam vi du khac vi tri thuong dung trong code mau 0).
    w = np.array([0.30, 0.25, 0.20, 0.20, 0.05])  # Client 4 (Byzantine) co w thap nhat
    gamma = 0.10
    suspicious = threshold_suspicious(w, gamma)
    assert suspicious.tolist() == [False, False, False, False, True]
    counts = confusion_counts(suspicious, byzantine_indices=[4])
    assert counts == {"TP": 1, "FP": 0, "TN": 4, "FN": 0}, counts
    rates = tpr_fpr(counts)
    assert rates["TPR"] == 1.0 and rates["FPR"] == 0.0, rates

    # Truong hop Byzantine KHONG bi phat hien (false negative) + 1 benign bi
    # oan (false positive)
    w2 = np.array([0.05, 0.30, 0.25, 0.20, 0.20])  # Client 0 (benign) bi gan nham thap nhat
    suspicious2 = threshold_suspicious(w2, gamma)
    assert suspicious2.tolist() == [True, False, False, False, False]
    counts2 = confusion_counts(suspicious2, byzantine_indices=[4])
    assert counts2 == {"TP": 0, "FP": 1, "TN": 3, "FN": 1}, counts2
    rates2 = tpr_fpr(counts2)
    assert rates2["TPR"] == 0.0 and rates2["FPR"] == 0.25, rates2

    # 2) aggregate_confusion_over_rounds: 3 round, 1 round bi bo qua (None)
    w_history = [w, None, w2]
    agg = aggregate_confusion_over_rounds(w_history, byzantine_indices=[4], gamma_trust=gamma)
    assert agg["num_rounds_skipped"] == 1
    assert agg["cumulative_counts"] == {"TP": 1, "FP": 1, "TN": 7, "FN": 1}, agg["cumulative_counts"]
    cum_rates = agg["cumulative_tpr_fpr"]
    assert abs(cum_rates["TPR"] - 0.5) < 1e-9
    assert abs(cum_rates["FPR"] - 1 / 8) < 1e-9

    # 3) trust_weight_trajectory_stats
    stats = trust_weight_trajectory_stats(w_history)
    assert stats["num_clients"] == 5
    assert stats["valid_rounds_matrix"].shape == (2, 5)
    np.testing.assert_allclose(stats["final_round_weights"], w2)
    np.testing.assert_allclose(stats["mean_per_client"], (w + w2) / 2)

    # 4) krum_selection_frequency: 10 round, Client 2 (benign) duoc chon 7
    #    lan, Client 4 (Byzantine) duoc chon 3 lan -- ky vong cua Krum la
    #    hau nhu khong bao gio chon trung Byzantine, nhung self-test chi
    #    kiem tra dung cong thuc ty le, khong gia dinh ket qua thuc nghiem.
    selected = [2, 2, 2, 4, 2, 2, 2, 4, 2, 4]
    freq = krum_selection_frequency(selected, num_clients=5)
    expected = np.array([0.0, 0.0, 0.7, 0.0, 0.3])
    np.testing.assert_allclose(freq, expected)
    assert abs(freq.sum() - 1.0) < 1e-9

    # 5) multi_krum_selection_frequency: 3 round, m=4 moi round
    sets = [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 3, 4]]
    freq_mk = multi_krum_selection_frequency(sets, num_clients=5)
    # Client0,1 luon duoc chon (3/3=1.0); Client2: 2/3; Client3: 2/3; Client4: 2/3
    np.testing.assert_allclose(freq_mk, np.array([1.0, 1.0, 2 / 3, 2 / 3, 2 / 3]))

    print("trust_metrics.py: tat ca self-test (pure numpy) PASS.")
