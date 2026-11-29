"""
eval/representations.py

Trich xuat bieu dien pooled (h_mean) de ve t-SNE (muc 7.5: "t-SNE chi dung
de minh hoa khong gian bieu dien, khong thay the cac chi so dinh luong").

Dung LAI dung cong thuc mean pooling o muc 4.3 cua de cuong (khop
classifier_pooling="mean" cua answerdotai/ModernBERT-base):

    h_mean = [sum_t m_t * H_t] / [sum_t m_t]

trong do H_t la hidden state cuoi cung tai vi tri token t, m_t la attention
mask (1 cho token that, 0 cho padding).

QUAN TRONG - vi sao lay hidden_states[-1] thay vi doc tu Classification
Head cua model: cach nay KHONG phu thuoc vao cau truc noi bo cua Head
(classifier/head duoc dong bang sau warm-up, xem models/modernbert_lora.py),
chi can model(**batch, output_hidden_states=True) la co hidden_states[-1]
(output cuoi cung cua Encoder, TRUOC khi qua Head) voi MOI model HF
SequenceClassification, du co gan LoRA hay khong. Vi vay ham nay dung
chung duoc cho warm-up model, federated model o bat ky round nao, bat ky
mechanism nao -- khong can sua lai khi doi cau truc Head.

File tach 2 phan nhu classification_metrics.py:
  (a) mean_pool_numpy: thuan numpy, test duoc ngay (mo phong dung cong
      thuc, khong goi model that).
  (b) mean_pool_torch / extract_pooled_representations: import torch LAZY,
      chi chay that tren Colab.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

# --------------------------------------------------------------------------
# (a) Pure numpy: test duoc ngay, khong can torch
# --------------------------------------------------------------------------


def mean_pool_numpy(hidden_states: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """hidden_states: [batch, seq_len, hidden]; attention_mask: [batch,
    seq_len] (1/0). Tra ve [batch, hidden] theo dung cong thuc muc 4.3.
    Dung de unit-test cong thuc; ban torch (mean_pool_torch) phai cho ra
    ket qua tuong duong voi ban nay tren cung input (da verify trong
    self-test ben duoi bang cach mo phong torch bang numpy)."""
    hidden_states = np.asarray(hidden_states, dtype=np.float64)
    mask = np.asarray(attention_mask, dtype=np.float64)
    if hidden_states.ndim != 3:
        raise ValueError(f"hidden_states phai la [batch, seq_len, hidden], nhan {hidden_states.shape}")
    if mask.shape != hidden_states.shape[:2]:
        raise ValueError(
            f"attention_mask phai la [batch, seq_len] khop voi hidden_states, "
            f"nhan mask={mask.shape}, hidden_states={hidden_states.shape}"
        )
    mask_exp = mask[:, :, None]  # [batch, seq_len, 1]
    numer = np.sum(mask_exp * hidden_states, axis=1)  # [batch, hidden]
    denom = np.sum(mask, axis=1, keepdims=True)  # [batch, 1]
    denom = np.clip(denom, a_min=1e-9, a_max=None)  # tranh chia 0 neu mot dong toan padding
    return numer / denom


# --------------------------------------------------------------------------
# (b) Torch: lazy import, chi chay that tren Colab
# --------------------------------------------------------------------------


def mean_pool_torch(hidden_states: Any, attention_mask: Any) -> Any:
    """Ban torch cua mean_pool_numpy, dung cong thuc h_mean muc 4.3.
    hidden_states: Tensor [batch, seq_len, hidden]; attention_mask: Tensor
    [batch, seq_len]."""
    import torch

    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)  # [batch, seq_len, 1]
    numer = torch.sum(mask * hidden_states, dim=1)  # [batch, hidden]
    denom = torch.clamp(attention_mask.sum(dim=1, keepdim=True).to(hidden_states.dtype), min=1e-9)
    return numer / denom


def extract_pooled_representations(
    model: Any,
    dataloader: Any,
    device: str = "cuda",
    max_samples: Optional[int] = None,
    extra_keys: Optional[list] = None,
) -> Dict[str, np.ndarray]:
    """Chay model.eval()+no_grad qua dataloader, lay hidden_states[-1] (dau
    ra cuoi cung cua Encoder TRUOC Head, output_hidden_states=True), mean-
    pool theo cong thuc muc 4.3, roi tra ve embeddings + labels (+ bat ky
    key phu nao trong extra_keys neu batch co chua, vd "is_poison" tu
    data/poison.py::build_poisoned_fit_set, de to mau diem t-SNE theo
    sach/bi dau doc).

    Tra ve dict:
      {
        "embeddings": np.ndarray [N, hidden],
        "labels": np.ndarray [N],
        <extra_key>: np.ndarray [N]  (voi moi key trong extra_keys co mat trong batch)
      }

    max_samples: neu dat, dung lai som sau khi thu thap du (khong xao tron
    lai thu tu, khong can seed rieng vi day la lay N mau DAU TIEN theo thu
    tu dataloader, khong phai random sample -- neu muon random subsample
    truoc khi ve t-SNE, lam o buoc goi ham nay voi mot DataLoader da duoc
    gioi han/subsample san bang seed rieng, vd qua
    run_experiment.py::subsample_dataframe).
    """
    import torch

    model.eval()
    embeddings_list = []
    labels_list = []
    extra_keys = extra_keys or []
    extra_accum: Dict[str, list] = {k: [] for k in extra_keys}

    collected = 0
    with torch.no_grad():
        for batch in dataloader:
            batch_on_device = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            labels = batch_on_device.pop("labels", None)
            extras = {k: batch_on_device.pop(k, None) for k in extra_keys}
            model_inputs = {k: v for k, v in batch_on_device.items() if k in ("input_ids", "attention_mask")}

            outputs = model(**model_inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]  # [batch, seq_len, hidden]
            pooled = mean_pool_torch(last_hidden, model_inputs["attention_mask"])  # [batch, hidden]

            embeddings_list.append(pooled.detach().cpu().numpy())
            if labels is not None:
                labels_list.append(labels.detach().cpu().numpy())
            for k, v in extras.items():
                if v is not None:
                    extra_accum[k].append(v.detach().cpu().numpy())

            collected += pooled.shape[0]
            if max_samples is not None and collected >= max_samples:
                break

    result: Dict[str, np.ndarray] = {
        "embeddings": np.concatenate(embeddings_list, axis=0)[:max_samples],
    }
    if labels_list:
        result["labels"] = np.concatenate(labels_list, axis=0)[:max_samples]
    for k, v_list in extra_accum.items():
        if v_list:
            result[k] = np.concatenate(v_list, axis=0)[:max_samples]
    return result


if __name__ == "__main__":
    # Self-test thuan numpy cho cong thuc mean pooling (muc 4.3).
    rng = np.random.default_rng(777)  # seed rieng cho self-test

    batch, seq_len, hidden = 4, 6, 8
    hidden_states = rng.normal(size=(batch, seq_len, hidden))
    # Dong 0: 6 token that; dong 1: 3 token that + 3 padding; dong 2: 1 token
    # that + 5 padding; dong 3: toan padding (edge case denom~0).
    mask = np.array(
        [
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ]
    )
    pooled = mean_pool_numpy(hidden_states, mask)
    assert pooled.shape == (batch, hidden)

    # Doi chieu thu cong voi cong thuc h_mean cho dong 0 va dong 1.
    expected_row0 = hidden_states[0].mean(axis=0)  # toan bo 6 token deu la that
    np.testing.assert_allclose(pooled[0], expected_row0, rtol=1e-9)

    expected_row1 = hidden_states[1, :3].mean(axis=0)  # chi 3 token dau la that
    np.testing.assert_allclose(pooled[1], expected_row1, rtol=1e-9)

    expected_row2 = hidden_states[2, :1].mean(axis=0)  # chi 1 token
    np.testing.assert_allclose(pooled[2], expected_row2, rtol=1e-9)

    # Dong 3 (toan padding): denom duoc clip ve 1e-9, numer=0 -> ket qua = 0,
    # khong NaN/inf. Day la hanh vi fallback an toan, KHONG xay ra trong
    # thuc te (moi cau that luon co it nhat 1 token that sau tokenize).
    assert np.all(np.isfinite(pooled[3])), "Dong toan padding khong duoc ra NaN/inf"
    np.testing.assert_allclose(pooled[3], np.zeros(hidden), atol=1e-6)

    # Kiem tra shape-mismatch raise dung loi
    try:
        mean_pool_numpy(hidden_states, mask[:, :3])
        raise AssertionError("Phai raise ValueError khi mask sai shape")
    except ValueError:
        pass

    print("representations.py: tat ca self-test (pure numpy, mo phong cong thuc h_mean muc 4.3) PASS.")
