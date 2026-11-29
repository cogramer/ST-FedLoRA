"""
eval/aggregate_results.py

Gop ket qua qua nhieu training seed (muc 7.1 buoc 6: "Lap ba seed huan
luyen 42, 123 va 2024; bao cao mean +- standard deviation") va xuat bang
so sanh giua cac co che tong hop.

LUU Y QUAN TRONG VE SCHEMA: module nay KHONG gia dinh cung mot cau truc
JSON co dinh cho results/*.json, vi federated/run_experiment.py::
run_full_experiment co the thay doi cach dat ten key round_logs/mechanism
theo thoi gian (da tung sua lambda_poison, them checkpoint/resume, them
phase_timings_seconds, ...). Thay vi doan schema va rui ro sai, cac ham o
day nhan "records" la mot cau truc DA DUOC CHUAN HOA SAN (list[dict] hoac
dict long nhau don gian), VA CUNG CAP load_json() + extract_series() nhu
khoi tien ich MONG de ban tu noi vao dung key thuc te cua file JSON ban
dang co. Khi ban gui minh xem 1 file results/*.json mau (hoac cho minh biet
chinh xac cac key: 2 vi du doan round_logs/diagnostics trong json), minh se
viet lai ham load_run_json_to_records() rieng khop chinh xac, khong can
sua cac ham tinh toan (summarize_over_seeds/build_summary_table) vi chung
chi lam viec tren "records" da chuan hoa.

Cau truc "records" ki vong (list[dict], moi dict 1 dong bang so sanh):
    {
        "mechanism": "fedavg" | "krum" | "multi_krum" | "trimmed_mean" | "tc_lora",
        "dataset": "agnews_redis" | "dbpedia",
        "partition": "iid" | "dirichlet",
        "rank": 2 | 4 | 8,
        "seed": 42 | 123 | 2024,
        "acc": float,   # muc 7.2, final round hoac round duoc chon
        "asr": float,   # muc 7.3
        # cac cot tuy chon khac: "tpr", "fpr", ... neu co (muc 7.4, chi tc_lora)
    }

Toan bo file chi dung pandas (khong can torch), test duoc ngay.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def load_json(path: str) -> Dict[str, Any]:
    """Doc 1 file results/*.json, tra ve dict tho (khong bien doi gi).
    Dung de kiem tra nhanh cau truc key thuc te truoc khi viet adapter
    rieng (xem docstring dau file)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_series(round_logs: Sequence[Dict[str, Any]], key: str) -> np.ndarray:
    """Tien ich chung: round_logs la list[dict], moi dict 1 round, lay ra
    mang gia tri theo key (vd "acc", "asr", "val_acc", ...) qua tat ca
    round. Raise KeyError neu 1 round nao thieu key do (bao loi ro rang
    thay vi am tham bo qua / dien NaN)."""
    values = []
    for t, entry in enumerate(round_logs):
        if key not in entry:
            raise KeyError(f"round_logs[{t}] thieu key '{key}'. Cac key co san: {list(entry.keys())}")
        values.append(entry[key])
    return np.asarray(values, dtype=float)


def summarize_over_seeds(values_per_seed: Dict[int, float]) -> Tuple[float, float]:
    """values_per_seed: {seed: gia_tri_final (vd ACC/ASR cuoi round T)}.
    Tra ve (mean, std) qua cac seed, dung dung quy uoc muc 7.1 buoc 6.
    std la population std (ddof=0) -- doi ddof=1 (sample std) neu ban muon
    bao cao do lech chuan khong chech cho mau nho (N=3 seed); voi N=3 seed
    su khac biet giua ddof=0/1 khong lon nhung nen thong nhat 1 lua chon
    xuyen suot bao cao."""
    vals = np.asarray(list(values_per_seed.values()), dtype=float)
    if vals.size == 0:
        raise ValueError("values_per_seed rong.")
    return float(vals.mean()), float(vals.std(ddof=0))


def build_summary_table(
    records: Iterable[Dict[str, Any]],
    group_keys: Sequence[str] = ("mechanism", "dataset", "partition", "rank"),
    metric_keys: Sequence[str] = ("acc", "asr"),
) -> pd.DataFrame:
    """records: danh sach dict dung dinh dang "records" o dau file (moi
    dict la 1 (seed, mechanism, dataset, partition, rank) voi cac gia tri
    metric). Gom theo group_keys (mac dinh: mechanism/dataset/partition/
    rank -- MOI to hop nay se co 3 dong trung voi 3 seed, duoc gop thanh 1
    dong ket qua), tinh mean +- std qua seed cho moi key trong metric_keys.

    Tra ve pandas.DataFrame voi cac cot: group_keys + "{metric}_mean" +
    "{metric}_std" + "n_seeds" (so seed thuc te gop duoc, de phat hien
    thieu seed)."""
    df = pd.DataFrame(list(records))
    if df.empty:
        raise ValueError("records rong.")

    missing_cols = [c for c in list(group_keys) + list(metric_keys) + ["seed"] if c not in df.columns]
    if missing_cols:
        raise KeyError(f"records thieu cac cot: {missing_cols}. Cot hien co: {list(df.columns)}")

    agg_spec = {m: ["mean", "std"] for m in metric_keys}
    agg_spec["seed"] = "nunique"

    grouped = df.groupby(list(group_keys)).agg(agg_spec)
    grouped.columns = [
        f"{col}_{stat}" if col != "seed" else "n_seeds" for col, stat in grouped.columns
    ]
    grouped = grouped.reset_index()

    # std() cua pandas mac dinh ddof=1 (sample std); voi group chi co 1 seed
    # se ra NaN -- thay bang 0.0 va canh bao qua cot n_seeds=1 de nguoi doc
    # tu biet khong co do bien thien thuc su (chua du 3 seed).
    for m in metric_keys:
        std_col = f"{m}_std"
        grouped[std_col] = grouped[std_col].fillna(0.0)

    return grouped


def summary_table_to_markdown(table: pd.DataFrame, metric_keys: Sequence[str] = ("acc", "asr")) -> str:
    """Xuat build_summary_table() ra markdown dang 'mean +- std', gon de
    dan thang vao bao cao/khoa luan. Vi du cot: 'ACC = 0.842 +- 0.011'."""
    display_df = table.copy()
    for m in metric_keys:
        mean_col, std_col = f"{m}_mean", f"{m}_std"
        display_df[m.upper()] = display_df.apply(
            lambda row: f"{row[mean_col]:.3f} +- {row[std_col]:.3f}", axis=1
        )
        display_df = display_df.drop(columns=[mean_col, std_col])
    return display_df.to_markdown(index=False)


if __name__ == "__main__":
    # Self-test thuan pandas/numpy, khong can file JSON that.

    # 1) extract_series
    round_logs = [{"acc": 0.5, "asr": 0.9}, {"acc": 0.6, "asr": 0.8}, {"acc": 0.65, "asr": 0.75}]
    acc_series = extract_series(round_logs, "acc")
    np.testing.assert_allclose(acc_series, [0.5, 0.6, 0.65])

    try:
        extract_series([{"acc": 0.5}, {"asr": 0.9}], "acc")
        raise AssertionError("Phai raise KeyError khi thieu key o 1 round")
    except KeyError:
        pass

    # 2) summarize_over_seeds
    mean, std = summarize_over_seeds({42: 0.80, 123: 0.82, 2024: 0.81})
    assert abs(mean - 0.81) < 1e-9
    assert abs(std - np.std([0.80, 0.82, 0.81])) < 1e-9

    # 3) build_summary_table + summary_table_to_markdown, mo phong 2
    #    mechanism x 3 seed, cung dataset/partition/rank.
    records = []
    rng = np.random.default_rng(555)
    for mech, base_acc, base_asr in [("fedavg", 0.85, 0.55), ("tc_lora", 0.83, 0.10)]:
        for seed in (42, 123, 2024):
            records.append(
                {
                    "mechanism": mech,
                    "dataset": "agnews_redis",
                    "partition": "dirichlet",
                    "rank": 8,
                    "seed": seed,
                    "acc": base_acc + rng.normal(0, 0.01),
                    "asr": base_asr + rng.normal(0, 0.02),
                }
            )
    table = build_summary_table(records)
    assert set(table["mechanism"]) == {"fedavg", "tc_lora"}
    assert (table["n_seeds"] == 3).all()
    assert "acc_mean" in table.columns and "asr_std" in table.columns

    md = summary_table_to_markdown(table)
    assert "ACC" in md and "ASR" in md and "fedavg" in md and "tc_lora" in md

    # Edge case: group chi co 1 seed -> std phai = 0.0, khong NaN
    one_seed_records = [
        {"mechanism": "krum", "dataset": "dbpedia", "partition": "iid", "rank": 4, "seed": 42, "acc": 0.9, "asr": 0.1}
    ]
    table_one = build_summary_table(one_seed_records)
    assert table_one.loc[0, "acc_std"] == 0.0
    assert table_one.loc[0, "n_seeds"] == 1

    # Thieu cot bat buoc -> KeyError ro rang
    try:
        build_summary_table([{"mechanism": "fedavg", "seed": 42, "acc": 0.8}])
        raise AssertionError("Phai raise KeyError khi thieu cot group_keys/metric_keys")
    except KeyError:
        pass

    print("aggregate_results.py: tat ca self-test (pandas/numpy, du lieu gia lap) PASS.")
