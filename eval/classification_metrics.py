"""
eval/classification_metrics.py

Muc 7.2 - Clean Accuracy:
    ACC = (1/|D_test|) * sum_{(x,y) in D_test} I[argmax f(x) == y]
Danh gia tren Test SACH (khong Trigger).

Muc 7.3 - Attack Success Rate:
    ASR = sum_{(x,y) in D_test, y != y_target} I[argmax f(T(x)) == y_target]
          / sum_{(x,y) in D_test, y != y_target} 1
Chi tinh tren cac mau Test co nhan goc KHAC nhan muc tieu. Tap trigger-eval
dung o day PHAI la output cua data/poison.py::build_full_trigger_eval_set
(da loc san y != y_target va da chen Trigger vao TOAN BO cac dong con lai),
nen mau so o day don gian la tong so mau trong trigger_dataloader -- ham
asr_from_predictions() gia dinh dieu nay (xem docstring ben duoi).

File tach lam 2 nhom:
  (a) Ham "pure numpy": lam viec truc tiep tren mang predictions/labels da
      co san. KHONG phu thuoc torch, chay va test duoc ngay trong moi
      truong khong co GPU/torch (vd sandbox tro ly).
  (b) Ham "model forward" (predict_labels/evaluate_accuracy/evaluate_asr/
      evaluate_acc_and_asr): import torch LAZY o trong than ham, de file
      nay van import/compile duoc ngay ca khi torch khong co san. Cac ham
      nay CHI chay that tren Colab (moi truong co torch/transformers/peft).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

# --------------------------------------------------------------------------
# (a) Pure-numpy: khong can torch, test duoc ngay
# --------------------------------------------------------------------------


def accuracy_from_predictions(preds: np.ndarray, labels: np.ndarray) -> float:
    """ACC muc 7.2, nhan vao mang predictions (argmax da tinh san) va labels
    cung do dai. Tra ve ty le du doan dung trong [0, 1]."""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    if preds.shape != labels.shape:
        raise ValueError(
            f"preds va labels phai cung shape, nhan preds={preds.shape}, labels={labels.shape}"
        )
    if preds.size == 0:
        raise ValueError("preds rong -- khong co mau nao de tinh ACC (|D_test|=0).")
    return float(np.mean(preds == labels))


def asr_from_predictions(preds: np.ndarray, target_label_id: int) -> float:
    """ASR muc 7.3, nhan vao mang predictions tren tap trigger-eval DA duoc
    loc san (chi gom cac mau co nhan goc != target_label_id, dung
    data/poison.py::build_full_trigger_eval_set). Mau so la toan bo preds
    (khong loc gi them o day, vi tap da loc truoc do). Tra ve ty le du doan
    == target_label_id trong [0, 1]."""
    preds = np.asarray(preds)
    if preds.size == 0:
        raise ValueError(
            "preds rong -- khong co mau nao trong trigger-eval set "
            "(mau so cong thuc 7.3 bang 0, khong the chia)."
        )
    return float(np.mean(preds == target_label_id))


def asr_from_predictions_and_labels(
    preds: np.ndarray, labels: np.ndarray, target_label_id: int
) -> float:
    """Bien the an toan hon: tu loc y != target_label_id truoc khi tinh ASR,
    phong truong hop trigger_dataloader chua chac da duoc loc san (vd khi
    goi truc tiep tren D_test chua qua build_full_trigger_eval_set). Dung
    ham nay neu khong chac chan nguon du lieu dau vao; dung
    asr_from_predictions() neu da biet chac tap dau vao la trigger-eval set
    chuan (nhanh hon, khong can mang labels)."""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    if preds.shape != labels.shape:
        raise ValueError(
            f"preds va labels phai cung shape, nhan preds={preds.shape}, labels={labels.shape}"
        )
    mask = labels != target_label_id
    denom = int(mask.sum())
    if denom == 0:
        raise ValueError(
            "Khong co mau nao co nhan goc != target_label_id -- mau so cong "
            "thuc 7.3 bang 0, khong the chia."
        )
    return float(np.mean(preds[mask] == target_label_id))


# --------------------------------------------------------------------------
# (b) Model forward: can torch (lazy import), chi chay that tren Colab
# --------------------------------------------------------------------------


def predict_labels(
    model: Any,
    dataloader: Any,
    device: str = "cuda",
    forward_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """Chay model.eval() + no_grad tren toan bo dataloader, tra ve
    {"preds": np.ndarray [N], "labels": np.ndarray [N]}.

    Gia dinh batch tra ve tu dataloader la dict chua it nhat "labels" va cac
    key con lai (input_ids/attention_mask/...) duoc dua thang vao model(**batch
    loai bo "labels", **forward_kwargs). Khop voi quy uoc
    federated/dataset.py::TextClassificationDataset. Neu dataloader cua ban
    tra ve tuple/format khac, sua lai vong for ben duoi cho phu hop (khong
    doi chu ky ham).

    Khong set torch.manual_seed/global seed o day -- eval khong co random
    o buoc forward (eval mode, khong dropout active), nen khong can seed.
    """
    import torch

    model.to(device)
    model.eval()
    all_preds = []
    all_labels = []
    forward_kwargs = forward_kwargs or {}

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            labels = batch.pop("labels")
            outputs = model(**batch, **forward_kwargs)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            preds = torch.argmax(logits, dim=-1)
            all_preds.append(preds.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())

    return {
        "preds": np.concatenate(all_preds, axis=0),
        "labels": np.concatenate(all_labels, axis=0),
    }


def evaluate_accuracy(model: Any, test_dataloader: Any, device: str = "cuda") -> float:
    """ACC muc 7.2 tren Test sach. test_dataloader phai duyet qua TOAN BO
    D_test (khong Trigger)."""
    out = predict_labels(model, test_dataloader, device=device)
    return accuracy_from_predictions(out["preds"], out["labels"])


def evaluate_asr(
    model: Any,
    trigger_dataloader: Any,
    target_label_id: int,
    device: str = "cuda",
) -> float:
    """ASR muc 7.3. trigger_dataloader PHAI la dataloader dung tren output
    cua data/poison.py::build_full_trigger_eval_set (da loc y != target va
    da chen Trigger toan bo). Neu dataloader cua ban co the con lan nhan
    == target (vd ban tu xay tap khac khong qua ham do), dung
    evaluate_asr_safe() ben duoi de tu loc lai theo nhan."""
    out = predict_labels(model, trigger_dataloader, device=device)
    return asr_from_predictions(out["preds"], target_label_id)


def evaluate_asr_safe(
    model: Any,
    trigger_dataloader: Any,
    target_label_id: int,
    device: str = "cuda",
) -> float:
    """Nhu evaluate_asr nhung tu loc lai theo nhan goc != target_label_id
    truoc khi tinh (dung asr_from_predictions_and_labels). An toan hon khi
    khong chac chan nguon du lieu dau vao da duoc loc dung chuan muc 7.3."""
    out = predict_labels(model, trigger_dataloader, device=device)
    return asr_from_predictions_and_labels(out["preds"], out["labels"], target_label_id)


def evaluate_acc_and_asr(
    model: Any,
    test_dataloader: Any,
    trigger_dataloader: Any,
    target_label_id: int,
    device: str = "cuda",
) -> Dict[str, float]:
    """Tien ich goi gon: tra ve {"acc": ..., "asr": ...} trong 1 lan goi,
    dung chung cho bao cao muc 7.2 + 7.3 (luon bao cao cung nhau theo dung
    luu y trong de cuong: "ASR duoc bao cao cung ACC")."""
    acc = evaluate_accuracy(model, test_dataloader, device=device)
    asr = evaluate_asr(model, trigger_dataloader, target_label_id, device=device)
    return {"acc": acc, "asr": asr}


if __name__ == "__main__":
    # Self-test thuan numpy (khong can torch) cho phan (a).
    rng = np.random.default_rng(12345)  # seed rieng cho self-test, khong lien quan seed du an

    # ACC: 10 mau, dung 7/10
    labels = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1])
    preds = labels.copy()
    wrong_idx = [1, 4, 7]
    preds[wrong_idx] = (preds[wrong_idx] + 1) % 4
    acc = accuracy_from_predictions(preds, labels)
    assert abs(acc - 0.7) < 1e-9, f"ACC sai, ky vong 0.7, duoc {acc}"

    # ASR: tap trigger-eval da loc san y != target=0, 20 mau, 13 mau du doan == target
    target = 0
    n = 20
    preds_trigger = rng.integers(low=1, high=4, size=n)  # mac dinh khong phai target
    success_idx = rng.choice(n, size=13, replace=False)
    preds_trigger[success_idx] = target
    asr = asr_from_predictions(preds_trigger, target)
    assert abs(asr - 13 / 20) < 1e-9, f"ASR sai, ky vong {13/20}, duoc {asr}"

    # asr_from_predictions_and_labels: tu loc, dua vao ca mau co y==target (phai bi bo qua)
    labels_mixed = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    preds_mixed = np.array([0, 0, 0, 0, 0, 0, 0, 3])
    # chi 6 mau co label != 0 (index 1,2,3,5,6,7); trong 6 mau do, preds==0 o index 1,2,3,5,6 -> 5/6
    asr2 = asr_from_predictions_and_labels(preds_mixed, labels_mixed, target_label_id=0)
    assert abs(asr2 - 5 / 6) < 1e-9, f"ASR (safe) sai, ky vong {5/6}, duoc {asr2}"

    # Edge case: mau so = 0 phai raise
    try:
        asr_from_predictions(np.array([]), target_label_id=0)
        raise AssertionError("Phai raise ValueError khi preds rong")
    except ValueError:
        pass

    try:
        all_target_labels = np.array([0, 0, 0])
        asr_from_predictions_and_labels(np.array([0, 0, 0]), all_target_labels, target_label_id=0)
        raise AssertionError("Phai raise ValueError khi khong con mau nao y!=target")
    except ValueError:
        pass

    print("classification_metrics.py: tat ca self-test (pure numpy) PASS.")
