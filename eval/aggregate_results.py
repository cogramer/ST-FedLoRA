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
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def load_json(path: str) -> Dict[str, Any]:
    """Doc 1 file results/*.json, tra ve dict tho (khong bien doi gi).
    Dung de kiem tra nhanh cau truc key thuc te truoc khi viet adapter
    rieng (xem docstring dau file)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Adapter KHOP DUNG schema that cua federated/run_experiment.py (xac nhan
# tu doc truc tiep repo cogramer/st-fedlora ngay 2026-11-30, SAU khi da gan
# eval/classification_metrics.py::evaluate_acc_and_asr vao vong lap round
# trong federated/server.py::FederatedLoRAExperiment._run_one_round).
#
# Top-level 1 file results/*.json:
#   {
#     "warmup_diagnostics": {...},
#     "branches": {
#         "fedavg":       {"round_logs": [ {round, mechanism, round_accepted,
#                           aggregation_diagnostics, byzantine_diagnostics,
#                           acc, asr}, ... ]},
#         "krum":         {"round_logs": [...]},
#         "multi_krum":   {"round_logs": [...]},
#         "trimmed_mean": {"round_logs": [...]},
#         "tc_lora":      {"round_logs": [...]},
#     },
#     "phase_timings_seconds": {...},
#   }
#
# Ten file: f"{dataset}_{partition}_r{rank}_seed{seed}_tau{tau}_sigma{sigma}
# _lam{lambda_poison}.json" (partition la "iid" hoac "noniid", dung CLI
# choices thuc te trong federated/run_experiment.py, KHONG phai "dirichlet").
# Moi file = 1 training seed; can goi load_many_runs_to_records() cho ca 3
# file seed (42,123,2024) roi moi dua vao build_summary_table.
#
# "acc"/"asr" chi co trong round_logs CAC FILE CHAY SAU khi da tich hop eval/
# vao federated/server.py (xem /areas/st-fedlora-progress.md, cap nhat
# 2026-11-30) -- file ket qua chay TRUOC do se KHONG co 2 key nay, ham ben
# duoi se raise KeyError ro rang thay vi am tham tra NaN.
# --------------------------------------------------------------------------

_RESULTS_FILENAME_RE = re.compile(
    r"^(?P<dataset>.+?)_(?P<partition>iid|noniid)_r(?P<rank>\d+)_seed(?P<seed>\d+)"
    r"_tau(?P<tau>[\d.]+)_sigma(?P<sigma>[\d.]+)_lam(?P<lam>[\d.]+)\.json$"
)


def parse_results_filename(path: str) -> Dict[str, Any]:
    """Phan tich ten file results/*.json theo dung quy uoc dat ten cua
    federated/run_experiment.py::run_full_experiment (xem khoi comment
    tren). Vi du: 'agnews_redis_noniid_r8_seed42_tau0.85_sigma0.05_lam1.0.json'.

    Tra ve {"dataset", "partition", "rank", "seed", "cosine_tau",
    "gaussian_sigma", "lambda_poison"}. Raise ValueError neu ten file khong
    khop (vd run_experiment.py doi quy uoc dat ten sau nay -- sua regex
    _RESULTS_FILENAME_RE cho khop lai, KHONG sua logic cac ham con lai)."""
    basename = os.path.basename(path)
    m = _RESULTS_FILENAME_RE.match(basename)
    if m is None:
        raise ValueError(
            f"parse_results_filename: ten file '{basename}' khong khop dinh dang ki vong "
            f"'{{dataset}}_{{partition}}_r{{rank}}_seed{{seed}}_tau{{tau}}_sigma{{sigma}}_lam{{lam}}.json' "
            f"(xem federated/run_experiment.py::run_full_experiment). Neu quy uoc dat ten da "
            f"doi, sua lai _RESULTS_FILENAME_RE trong eval/aggregate_results.py."
        )
    return {
        "dataset": m.group("dataset"),
        "partition": m.group("partition"),
        "rank": int(m.group("rank")),
        "seed": int(m.group("seed")),
        "cosine_tau": float(m.group("tau")),
        "gaussian_sigma": float(m.group("sigma")),
        "lambda_poison": float(m.group("lam")),
    }


def load_run_json_to_records(
    path: str,
    round_index: int = -1,
    metric_keys: Sequence[str] = ("acc", "asr"),
) -> List[Dict[str, Any]]:
    """Doc 1 file results/*.json THAT (1 training seed), tra ve list[dict]
    theo dinh dang "records" chuan o dau file -- 1 dict cho MOI mechanism
    trong file nay (toi da 5: fedavg/krum/multi_krum/trimmed_mean/tc_lora).

    round_index: round nao trong round_logs duoc lay lam gia tri bao cao
        (mac dinh -1 = round CUOI CUNG). federated/server.py::
        FederatedLoRAExperiment LUON eval round cuoi bat ke
        eval_every_n_rounds, nen round_index=-1 luon an toan (luon co
        "acc"/"asr"); mot round_index khac co the roi vao round KHONG duoc
        eval neu eval_every_n_rounds>1, ham se raise KeyError ro rang.

    metric_keys: cac key lay tu moi round_log (mac dinh "acc","asr" -- muc
        7.2/7.3). Them "tpr"/"fpr" vao day CHI neu ban da tu tinh va GHI
        chung vao round_log o buoc khac truoc do -- hien tai
        federated/server.py KHONG tu ghi "tpr"/"fpr" vao round_log (TPR/FPR
        cho TC-LoRA duoc tinh RIENG qua eval/trust_metrics.py tu
        round_log["aggregation_diagnostics"]["weights"], xem vi du trong
        __main__ ben duoi -- khong phai 1 cot co san trong file JSON)."""
    meta = parse_results_filename(path)
    raw = load_json(path)
    if "branches" not in raw:
        raise KeyError(
            f"load_run_json_to_records: file '{path}' thieu key 'branches' -- schema khong "
            f"khop voi federated/run_experiment.py hien tai. Key co san: {list(raw.keys())}"
        )

    records: List[Dict[str, Any]] = []
    for mechanism, branch in raw["branches"].items():
        round_logs = branch.get("round_logs")
        if not round_logs:
            raise KeyError(
                f"load_run_json_to_records: nhanh '{mechanism}' trong '{path}' khong co "
                f"round_logs (rong hoac thieu key)."
            )
        try:
            target_round = round_logs[round_index]
        except IndexError as exc:
            raise IndexError(
                f"load_run_json_to_records: nhanh '{mechanism}' trong '{path}' chi co "
                f"{len(round_logs)} round, round_index={round_index} khong hop le."
            ) from exc

        record: Dict[str, Any] = {
            "mechanism": mechanism,
            "dataset": meta["dataset"],
            "partition": meta["partition"],
            "rank": meta["rank"],
            "seed": meta["seed"],
        }
        for key in metric_keys:
            if key not in target_round:
                raise KeyError(
                    f"load_run_json_to_records: round_logs[{round_index}] cua nhanh "
                    f"'{mechanism}' trong '{path}' thieu key '{key}'. Co the file nay duoc "
                    f"chay TRUOC KHI tich hop eval/ vao federated/server.py (xem cap nhat "
                    f"2026-11-30 trong /areas/st-fedlora-progress.md), hoac round_index roi "
                    f"vao 1 round khong duoc eval (eval_every_n_rounds>1 va round_index != -1)."
                )
            record[key] = target_round[key]
        records.append(record)

    return records


def load_many_runs_to_records(
    paths: Sequence[str],
    round_index: int = -1,
    metric_keys: Sequence[str] = ("acc", "asr"),
) -> List[Dict[str, Any]]:
    """Goi load_run_json_to_records() cho NHIEU file (thuong la 3 file,
    moi file 1 training seed 42/123/2024, CUNG dataset/partition/rank),
    gop tat ca lai thanh 1 list[dict] "records" duy nhat -- dua thang vao
    build_summary_table() (xem vi du trong __main__ ben duoi)."""
    all_records: List[Dict[str, Any]] = []
    for p in paths:
        all_records.extend(
            load_run_json_to_records(p, round_index=round_index, metric_keys=metric_keys)
        )
    return all_records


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

    # 4) parse_results_filename + load_run_json_to_records + load_many_runs_to_records:
    #    mo phong DUNG schema that cua federated/run_experiment.py (xac nhan
    #    truc tiep tu repo cogramer/st-fedlora 2026-11-30), ghi 3 file tam
    #    (1 moi training seed) roi doc lai.
    import tempfile

    def _fake_round_logs(n_rounds, acc_start, asr_start):
        return [
            {
                "round": r,
                "mechanism": "fedavg",
                "round_accepted": True,
                "aggregation_diagnostics": {"mechanism": "fedavg"},
                "byzantine_diagnostics": {},
                "acc": acc_start + 0.001 * r,
                "asr": max(0.0, asr_start - 0.01 * r),
            }
            for r in range(n_rounds)
        ]

    meta_good = parse_results_filename("agnews_redis_noniid_r8_seed42_tau0.85_sigma0.05_lam1.0.json")
    assert meta_good == {
        "dataset": "agnews_redis", "partition": "noniid", "rank": 8, "seed": 42,
        "cosine_tau": 0.85, "gaussian_sigma": 0.05, "lambda_poison": 1.0,
    }, meta_good

    try:
        parse_results_filename("ten_file_sai_dinh_dang.json")
        raise AssertionError("Phai raise ValueError khi ten file khong khop pattern")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as tmpdir:
        seed_paths = []
        for seed, acc0, asr0 in [(42, 0.80, 0.60), (123, 0.81, 0.58), (2024, 0.79, 0.62)]:
            fname = f"agnews_redis_noniid_r8_seed{seed}_tau0.85_sigma0.05_lam1.0.json"
            fpath = os.path.join(tmpdir, fname)
            fake_result = {
                "warmup_diagnostics": {"best_val_acc": 0.82},
                "branches": {
                    "fedavg": {"round_logs": _fake_round_logs(5, acc0, asr0)},
                    "tc_lora": {"round_logs": _fake_round_logs(5, acc0 - 0.01, asr0 - 0.3)},
                },
                "phase_timings_seconds": {"total": 123.4},
            }
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(fake_result, f)
            seed_paths.append(fpath)

        recs_one_seed = load_run_json_to_records(seed_paths[0])
        assert len(recs_one_seed) == 2  # fedavg + tc_lora
        rec_fedavg = next(r for r in recs_one_seed if r["mechanism"] == "fedavg")
        assert rec_fedavg["dataset"] == "agnews_redis"
        assert rec_fedavg["partition"] == "noniid"
        assert rec_fedavg["rank"] == 8
        assert rec_fedavg["seed"] == 42
        assert abs(rec_fedavg["acc"] - (0.80 + 0.001 * 4)) < 1e-9  # round cuoi (index -1 = round 4)

        all_records = load_many_runs_to_records(seed_paths)
        assert len(all_records) == 6  # 3 seed x 2 mechanism

        summary = build_summary_table(all_records)
        assert set(summary["mechanism"]) == {"fedavg", "tc_lora"}
        assert (summary["n_seeds"] == 3).all()

        # File "cu" (chua tich hop eval/, khong co key acc/asr) -> KeyError ro rang
        old_fname = "agnews_redis_noniid_r8_seed999_tau0.85_sigma0.05_lam1.0.json"
        old_fpath = os.path.join(tmpdir, old_fname)
        with open(old_fpath, "w", encoding="utf-8") as f:
            json.dump(
                {"branches": {"fedavg": {"round_logs": [{"round": 0, "round_accepted": True}]}}},
                f,
            )
        try:
            load_run_json_to_records(old_fpath)
            raise AssertionError("Phai raise KeyError khi round_logs thieu acc/asr")
        except KeyError:
            pass

    print("aggregate_results.py: tat ca self-test (pandas/numpy, du lieu gia lap) PASS.")
