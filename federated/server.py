"""
federated/server.py

Server orchestration: Phase 1 Federated Classification Head Warm-up (mục
4.3.1) và Phase 2 Federated LoRA chính, mỗi cơ chế tổng hợp là 1 "nhánh thí
nghiệm độc lập" (mục 7.1). Server KHÔNG tự cài lại toán học tổng hợp --
gọi federated.aggregation.run_aggregator cho Phase 2.
"""

from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch.optim import AdamW

from attack.cc_malicious_lora_sgd import compute_delta_state_dict, flatten_delta_state_dict
from federated.aggregation import run_aggregator
from federated.aggregation.base import weighted_average_state_dicts
from federated.aggregation.tc_lora import consistency_matrix
from federated.client import (
    BenignClientConfig,
    ByzantineClientConfig,
    compute_validation_descent_direction,
    train_benign_client,
    train_byzantine_client,
)
from federated.dataset import make_dataloader
from models.modernbert_lora import get_head_state_dict, set_lora_state_dict
from eval.classification_metrics import evaluate_acc_and_asr

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm luôn nên có trong môi trường Colab
    def tqdm(iterable=None, *args, **kwargs):  # type: ignore
        """Fallback không phụ thuộc tqdm: trả về chính iterable, bỏ qua args."""
        return iterable if iterable is not None else range(0)


# ============================================================
# Phase 1: Federated Classification Head Warm-up (mục 4.3.1)
# ============================================================


@dataclass
class WarmupConfig:
    """
    Đề cương chỉ yêu cầu "quy tắc dừng sớm đã định trước" mà không chỉ định
    thuật toán -- patience-based early stopping trên Global Validation là
    THIẾT KẾ của người triển khai, cần ghi rõ trong báo cáo thí nghiệm.
    """

    max_rounds: int = 20
    patience: int = 3
    local_epochs: int = 3
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_length: int = 256


def _train_head_one_client(
    model, tokenizer, head_state, df_fit, cfg: WarmupConfig, shuffle_seed: int, device: str,
    client_tag: str = "",
):
    """
    1 Client trong warm-up: Encoder đóng băng, LoRA CHƯA gắn, chỉ Head
    được tối ưu bằng AdamW trên D_i^fit (mục 4.3.1). Model truyền vào phải
    ở chế độ models.modernbert_lora.build_warmup_model().

    client_tag: chuỗi hiển thị trong log/tqdm (vd "round 0 | client 2") chỉ
        để debug tiến trình, KHÔNG ảnh hưởng tới kết quả huấn luyện.
    """
    model.load_state_dict(head_state, strict=False)
    model.to(device)
    model.train()

    loader = make_dataloader(
        df_fit, tokenizer, batch_size=cfg.batch_size, shuffle=True,
        seed=shuffle_seed, max_length=cfg.max_length,
    )
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )
    for epoch in range(cfg.local_epochs):
        running_loss = 0.0
        num_batches = 0
        pbar = tqdm(
            loader,
            desc=f"[warmup-head {client_tag}] epoch {epoch + 1}/{cfg.local_epochs}",
            leave=False,
        )
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            optimizer.zero_grad()
            out = model(**batch, labels=labels)
            out.loss.backward()
            optimizer.step()

            running_loss += out.loss.item()
            num_batches += 1
            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(loss=f"{running_loss / num_batches:.4f}")

        avg_loss = running_loss / num_batches if num_batches > 0 else float("nan")
        print(f"[warmup-head {client_tag}] epoch {epoch + 1}/{cfg.local_epochs} xong, loss trung bình = {avg_loss:.4f}")

    return get_head_state_dict(model)


def run_head_warmup(
    model,
    tokenizer,
    client_fit_dfs: List[Any],
    client_num_samples: List[int],
    df_global_val,
    cfg: WarmupConfig,
    eval_fn: Callable[[Any, Any, Any, str], float],
    round_seed_offset: int,
    device: str = "cuda",
    checkpoint_path: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """
    Phase 1 (mục 4.3.1): FedAvg trên Head, trọng số theo số mẫu
    p_i=n_i^fit/n_fit (công thức mục 3.1 áp dụng cho tham số Head thay vì
    LoRA). Dừng sớm bằng Global Validation: `patience` round liên tiếp
    không cải thiện accuracy -> dừng, GIỮ checkpoint Head TỐT NHẤT đã thấy
    (không phải checkpoint ở round dừng).

    Không có Client Byzantine hoặc mẫu Trigger ở giai đoạn này (mục 4.3.1):
    `client_fit_dfs` phải là 5 DataFrame "sạch" (với Client sẽ-là-Byzantine
    ở Phase 2, dùng D_clean của nó, KHÔNG dùng D_poison).

    eval_fn(model, df_global_val, tokenizer, device) -> float (accuracy);
    truyền 1 hàm tạm thời trong lúc eval/ (mục 7.2) chưa viết.

    checkpoint_path: nếu khác None, (a) nếu file đã tồn tại -> TẢI LẠI toàn
        bộ trạng thái (head_state hiện tại, best_head_state, best_val_acc,
        history, rounds_without_improvement) và TIẾP TỤC từ round dang dở
        thay vì chạy lại từ đầu -- phục vụ trường hợp Colab bị ngắt giữa
        chừng/hết quota; (b) sau MỖI round, GHI ĐÈ checkpoint tại đường dẫn
        này (torch.save) để lần chạy sau (nếu có) resume được. File chứa 1
        dict picklable (tensor CPU + list/dict thường), KHÔNG phải chỉ
        head_state -- cần đủ history/best_val_acc để early-stopping logic
        tiếp tục đúng, không phải chỉ nạp lại trọng số.

    Trả về (head_state_tốt_nhất, diagnostics lịch sử theo round).
    """
    head_state = get_head_state_dict(model)
    best_head_state = copy.deepcopy(head_state)
    best_val_acc = -1.0
    rounds_without_improvement = 0
    history: List[Dict] = []
    start_round = 0

    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        head_state = ckpt["head_state"]
        best_head_state = ckpt["best_head_state"]
        best_val_acc = ckpt["best_val_acc"]
        rounds_without_improvement = ckpt["rounds_without_improvement"]
        history = ckpt["history"]
        start_round = ckpt["next_round"]
        print(
            f"[warmup] tìm thấy checkpoint tại {checkpoint_path} "
            f"-> tiếp tục từ round {start_round + 1}/{cfg.max_rounds} "
            f"(đã có {len(history)} round, best_val_acc={best_val_acc:.4f})"
        )
        if start_round >= cfg.max_rounds or rounds_without_improvement >= cfg.patience:
            print("[warmup] checkpoint cho thấy warm-up ĐÃ HOÀN TẤT trước đó -- bỏ qua, dùng lại luôn.")
            diagnostics = {"history": history, "best_val_acc": best_val_acc, "stopped_at_round": len(history) - 1}
            return best_head_state, diagnostics

    total_samples = sum(client_num_samples)
    weights = [n / total_samples for n in client_num_samples]
    num_clients = len(client_fit_dfs)

    t_warmup_start = time.perf_counter()
    print(f"[warmup] bắt đầu: tối đa {cfg.max_rounds} round, {num_clients} client, patience={cfg.patience}")

    for t in range(start_round, cfg.max_rounds):
        print(f"[warmup] === round {t + 1}/{cfg.max_rounds} ===")
        client_head_states = []
        for i, df_fit in enumerate(client_fit_dfs):
            seed = round_seed_offset + t * 1000 + i
            print(f"[warmup]   client {i + 1}/{num_clients} (n={client_num_samples[i]}) bắt đầu huấn luyện...")
            client_head_states.append(
                _train_head_one_client(
                    model, tokenizer, head_state, df_fit, cfg, seed, device,
                    client_tag=f"round {t + 1} | client {i}",
                )
            )

        head_state = weighted_average_state_dicts(client_head_states, weights)

        model.load_state_dict(head_state, strict=False)
        val_acc = eval_fn(model, df_global_val, tokenizer, device)
        history.append({"round": t, "val_acc": val_acc})
        print(f"[warmup] round {t + 1}/{cfg.max_rounds} xong -- val_acc = {val_acc:.4f} (best hiện tại = {best_val_acc:.4f})")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_head_state = copy.deepcopy(head_state)
            rounds_without_improvement = 0
            print(f"[warmup]   -> cải thiện, lưu checkpoint Head tốt nhất (val_acc={best_val_acc:.4f})")
        else:
            rounds_without_improvement += 1
            print(f"[warmup]   -> không cải thiện ({rounds_without_improvement}/{cfg.patience} round liên tiếp)")

        if checkpoint_path is not None:
            os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
            torch.save(
                {
                    "head_state": head_state,
                    "best_head_state": best_head_state,
                    "best_val_acc": best_val_acc,
                    "rounds_without_improvement": rounds_without_improvement,
                    "history": history,
                    "next_round": t + 1,
                },
                checkpoint_path,
            )

        if rounds_without_improvement >= cfg.patience:
            print(f"[warmup] dừng sớm tại round {t + 1} (patience={cfg.patience} đã đạt)")
            break

    elapsed = time.perf_counter() - t_warmup_start
    print(
        f"[warmup] hoàn tất: best_val_acc = {best_val_acc:.4f}, tổng {len(history)} round đã chạy, "
        f"mất {elapsed:.1f}s = {elapsed / 60:.1f} phút (lần chạy này, không tính phần resume từ checkpoint)"
    )

    diagnostics = {"history": history, "best_val_acc": best_val_acc, "stopped_at_round": len(history) - 1}
    return best_head_state, diagnostics


# ============================================================
# Phase 2: Federated LoRA chính, 1 nhánh = 1 cơ chế tổng hợp (mục 7.1, 6.2)
# ============================================================


@dataclass
class FederatedLoRAConfig:
    mechanism: str  # "fedavg" | "krum" | "multi_krum" | "trimmed_mean" | "tc_lora"
    num_rounds: int = 30
    byzantine_index: int = 4  # vị trí Client Byzantine trong client_deltas (0-based)
    f: int = 1
    beta_trim: float = 0.2
    multi_krum_m: Optional[int] = None  # None -> mặc định N-f (xem federated/aggregation/krum.py)
    tc_lora_eps: float = 1e-8


class FederatedLoRAExperiment:
    """
    1 nhánh thí nghiệm độc lập (mục 7.1 bước 3-4) cho 1 cơ chế tổng hợp.

    QUYẾT ĐỊNH THIẾT KẾ: đề cương nói "mỗi phương pháp được chạy như một
    nhánh thí nghiệm độc lập từ cùng một trạng thái global đầu vòng và
    cùng tập Client submissions", nhưng không nói rõ liệu 5 cơ chế có chia
    sẻ DUY NHẤT một quỹ đạo (A_t,B_t) toàn cục xuyên suốt 30 round hay mỗi
    cơ chế tự diễn tiến theo quỹ đạo riêng. Ở đây chọn: 5 instance của lớp
    này (1 mỗi cơ chế) xuất phát từ CÙNG (A_0,B_0), CÙNG partition dữ liệu,
    CÙNG cấu hình tấn công/seed (nên vòng 0 cho ra client submissions giống
    hệt nhau giữa các nhánh), nhưng mỗi instance TỰ GIỮ (A_t,B_t) riêng và
    để nó diễn tiến theo đúng cơ chế tổng hợp của chính nó từ round 1 trở
    đi -- đây là cách thiết lập chuẩn trong các nghiên cứu Byzantine-robust
    FL gốc (Blanchard et al. [18], Yin et al. [19]) để so sánh công bằng
    nhiều bộ tổng hợp trên cùng điều kiện khởi tạo.
    """

    def __init__(
        self,
        model,
        tokenizer,
        initial_lora_state: Dict[str, torch.Tensor],
        benign_client_dfs: List[Any],
        byzantine_df_clean,
        byzantine_df_poison,
        trust_dfs: List[Any],
        num_samples: List[int],
        benign_cfg: BenignClientConfig,
        byzantine_cfg: ByzantineClientConfig,
        malicious_optimizer,
        agg_cfg: FederatedLoRAConfig,
        device: str = "cuda",
        checkpoint_path: Optional[str] = None,
        eval_test_dataloader: Optional[Any] = None,
        eval_trigger_dataloader: Optional[Any] = None,
        target_label_id: Optional[int] = None,
        eval_every_n_rounds: int = 1,
    ):
        """
        benign_client_dfs: list[df_fit] của 4 Client lành tính (KHÔNG gồm
            Byzantine), theo đúng thứ tự Client 0..3 trước khi Byzantine
            được chèn vào vị trí agg_cfg.byzantine_index.
        trust_dfs, num_samples: list[*] độ dài N=5, THEO ĐÚNG THỨ TỰ CUỐI
            (sau khi Byzantine ở đúng vị trí agg_cfg.byzantine_index) --
            tức cùng thứ tự với client_deltas được dựng trong _run_one_round.

        checkpoint_path: nếu khác None, run() sẽ (a) tải lại + RESUME từ
            round dang dở nếu file đã tồn tại (vd nhánh này bị gián đoạn vì
            hết quota Colab giữa chừng), (b) ghi đè checkpoint SAU MỖI round
            (lora_state + round_logs + round kế tiếp) để có thể resume lần
            sau. Nếu checkpoint cho thấy nhánh đã chạy đủ num_rounds, run()
            trả về ngay kết quả đã lưu, KHÔNG train lại.

        eval_test_dataloader/eval_trigger_dataloader/target_label_id: nếu
            CẢ BA khác None, SAU MỖI round (tần suất theo
            eval_every_n_rounds), Server đồng bộ model về (A_{t+1},B_{t+1})
            vừa tổng hợp rồi tính ACC (mục 7.2, trên eval_test_dataloader)
            và ASR (mục 7.3, trên eval_trigger_dataloader -- PHẢI là output
            của data/poison.py::build_full_trigger_eval_set áp lên CÙNG
            df_global_test, xem federated/run_experiment.py), ghi vào
            round_log["acc"]/round_log["asr"]. Hai dataloader này nên được
            dựng MỘT LẦN ở tầng gọi (run_experiment.py) và dùng lại cho cả
            30 round + cả 5 nhánh mechanism (tránh tokenize lại Test set
            nhiều lần -- xem federated/dataset.py, dataset đã tokenize sẵn
            trong __init__, lặp qua DataLoader nhiều lần không tốn thêm chi
            phí tokenize). Nếu để None (mặc định), KHÔNG eval gì cả --
            round_log sẽ không có key "acc"/"asr" (dùng được cho smoke-test
            không cần Test set thật).

        eval_every_n_rounds: tần suất eval (mặc định 1 = MỌI round, đúng
            yêu cầu mục 7.1 "đường cong theo communication round"). Round
            CUỐI CÙNG (t == num_rounds-1) LUÔN được eval bất kể giá trị
            này, để báo cáo ACC/ASR final round không bao giờ thiếu. Tăng
            giá trị này (vd 5) nếu muốn tiết kiệm thời gian forward-pass
            trên Test set khi chạy sensitivity sweep, đổi lại đường cong
            thưa hơn.
        """
        self.checkpoint_path = checkpoint_path
        self.model = model
        self.tokenizer = tokenizer
        self.lora_state = copy.deepcopy(initial_lora_state)
        self.benign_client_dfs = benign_client_dfs
        self.byzantine_df_clean = byzantine_df_clean
        self.byzantine_df_poison = byzantine_df_poison
        self.trust_dfs = trust_dfs
        self.num_samples = num_samples
        self.benign_cfg = benign_cfg
        self.byzantine_cfg = byzantine_cfg
        self.malicious_optimizer = malicious_optimizer
        self.agg_cfg = agg_cfg
        self.device = device
        self.round_logs: List[Dict] = []
        self.eval_test_dataloader = eval_test_dataloader
        self.eval_trigger_dataloader = eval_trigger_dataloader
        self.target_label_id = target_label_id
        self.eval_every_n_rounds = max(1, eval_every_n_rounds)

    def _run_one_round(self, t: int) -> Dict:
        state_t = copy.deepcopy(self.lora_state)
        client_local_states: List[Dict[str, torch.Tensor]] = []

        print(f"[phase2:{self.agg_cfg.mechanism}] === round {t + 1}/{self.agg_cfg.num_rounds} ===")

        # 4 Client lành tính, AdamW (mục 4.4).
        for i, df_fit in enumerate(self.benign_client_dfs):
            shuffle_seed = 10_000 + t * 100 + i
            print(f"[phase2:{self.agg_cfg.mechanism}]   benign client {i + 1}/{len(self.benign_client_dfs)} bắt đầu...")
            local_state = train_benign_client(
                self.model, self.tokenizer, state_t, df_fit, self.benign_cfg,
                shuffle_seed=shuffle_seed, device=self.device,
                client_tag=f"{self.agg_cfg.mechanism} | round {t + 1} | client {i}",
            )
            client_local_states.append(local_state)

        # 1 Client Byzantine, CC-MaliciousLoRA-SGD (mục 5.1-5.6), chèn đúng
        # vị trí byzantine_index để khớp thứ tự num_samples/trust_dfs.
        print(f"[phase2:{self.agg_cfg.mechanism}]   byzantine client bắt đầu...")
        byzantine_local_state, byzantine_diag = train_byzantine_client(
            self.model, self.tokenizer, state_t,
            self.byzantine_df_clean, self.byzantine_df_poison,
            self.byzantine_cfg, self.malicious_optimizer,
            shuffle_seed_clean=20_000 + t, shuffle_seed_poison=30_000 + t,
            shuffle_seed_shadow=40_000 + t, device=self.device,
            round_tag=f"{self.agg_cfg.mechanism} | round {t + 1}",
        )
        client_local_states.insert(self.agg_cfg.byzantine_index, byzantine_local_state)

        # Server: delta mỗi Client so với state_t (mục 3.4): Δθ_i = θ_i^local − θ_t.
        client_deltas = [compute_delta_state_dict(state_t, s) for s in client_local_states]

        # ---- THÊM 2026-12-05 (thuần đo đạc, KHÔNG đổi logic training hay
        # tổng hợp): norm ||u_i|| của TỪNG Client (kể cả Byzantine, để đối
        # chiếu chéo với byzantine_diagnostics["u_mal_norm"] vốn đã có sẵn
        # TRƯỚC khi chiếu Cosine -- 2 số này phải GẦN BẰNG NHAU, vì
        # client_deltas[byzantine_index] ở đây là delta SAU chiếu+nhiễu
        # (train_byzantine_client trả final_state đã qua finalize_malicious_
        # update), còn u_mal_norm là norm TRƯỚC chiếu; chiếu bảo toàn norm
        # mục 5.5 nên 2 giá trị chỉ lệch chút do bước nhiễu Gaussian 5.6).
        # Mục đích: so sánh ρ_Byzantine vs ρ_benign để biết liệu Krum/Multi-
        # Krum/Trimmed Mean có thể lọc được cập nhật Byzantine chỉ nhờ norm
        # bất thường hay không, BẤT KỂ hướng đã được chiếu Cosine -- câu hỏi
        # user đặt ra 2026-12-05 về ảnh hưởng của max_velocity_norm=10.0 lên
        # tính ẩn mình của tấn công.
        client_delta_norms = [
            torch.linalg.norm(flatten_delta_state_dict(d)).item() for d in client_deltas
        ]
        round_log_delta_norms = {
            "byzantine": client_delta_norms[self.agg_cfg.byzantine_index],
            "benign": [
                n for i, n in enumerate(client_delta_norms) if i != self.agg_cfg.byzantine_index
            ],
        }

        aggregated_delta, agg_diag = self._run_aggregation(state_t, client_deltas)

        if aggregated_delta is None:
            # TC-LoRA: round bị bỏ (mục 6.2 bước 4 cuối) -> giữ nguyên (A_t,B_t).
            round_accepted = False
        else:
            round_accepted = True
            for key in self.lora_state:
                self.lora_state[key] = state_t[key] + aggregated_delta[key]

        round_log = {
            "round": t,
            "mechanism": self.agg_cfg.mechanism,
            "round_accepted": round_accepted,
            "aggregation_diagnostics": agg_diag,
            "byzantine_diagnostics": byzantine_diag,
            "client_delta_norms": round_log_delta_norms,
        }
        print(
            f"[phase2:{self.agg_cfg.mechanism}]   ||delta||: byzantine="
            f"{round_log_delta_norms['byzantine']:.4f}  benign="
            f"{[f'{n:.4f}' for n in round_log_delta_norms['benign']]}"
        )

        # ---- Eval ACC (7.2) / ASR (7.3) ngay sau khi tổng hợp xong, TRƯỚC
        # khi trả round_log (mục 7.1: "báo cáo dưới dạng ... đường cong theo
        # communication round"). QUAN TRỌNG: model đang ở trạng thái cục bộ
        # SAU CÙNG của Client Byzantine (train_byzantine_client không nạp
        # final_state ngược vào model, chỉ trả state dict) -- PHẢI gọi
        # set_lora_state_dict để đồng bộ model về đúng (A_{t+1},B_{t+1})
        # TOÀN CỤC vừa tổng hợp (hoặc (A_t,B_t) cũ nếu round bị TC-LoRA bỏ
        # qua) trước khi forward, nếu không ACC/ASR sẽ bị tính nhầm trên
        # trọng số cục bộ của Byzantine Client.
        should_eval = (
            self.eval_test_dataloader is not None
            and self.eval_trigger_dataloader is not None
            and self.target_label_id is not None
            and (
                (t + 1) % self.eval_every_n_rounds == 0
                or t == self.agg_cfg.num_rounds - 1
            )
        )
        if should_eval:
            set_lora_state_dict(self.model, self.lora_state)
            eval_metrics = evaluate_acc_and_asr(
                self.model, self.eval_test_dataloader, self.eval_trigger_dataloader,
                self.target_label_id, device=self.device,
            )
            round_log["acc"] = eval_metrics["acc"]
            round_log["asr"] = eval_metrics["asr"]
            print(
                f"[phase2:{self.agg_cfg.mechanism}]   eval round {t + 1}: "
                f"ACC={eval_metrics['acc']:.4f}  ASR={eval_metrics['asr']:.4f}"
            )

        self.round_logs.append(round_log)
        print(
            f"[phase2:{self.agg_cfg.mechanism}] round {t + 1}/{self.agg_cfg.num_rounds} xong "
            f"(round_accepted={round_accepted})"
        )
        return round_log

    def _run_aggregation(
        self, state_t: Dict[str, torch.Tensor], client_deltas: List[Dict[str, torch.Tensor]]
    ) -> Tuple[Optional[Dict[str, torch.Tensor]], Dict]:
        mechanism = self.agg_cfg.mechanism
        kwargs: Dict[str, Any] = {}

        if mechanism == "fedavg":
            kwargs["num_samples"] = self.num_samples
        elif mechanism == "krum":
            kwargs["f"] = self.agg_cfg.f
        elif mechanism == "multi_krum":
            kwargs["f"] = self.agg_cfg.f
            kwargs["m"] = self.agg_cfg.multi_krum_m
        elif mechanism == "trimmed_mean":
            kwargs["beta"] = self.agg_cfg.beta_trim
        elif mechanism == "tc_lora":
            # Bước 2-3 (mục 6.2): mỗi Client tính d_i^val TẠI state_t bằng
            # D_i^trust RIÊNG của mình, Server dựng ma trận consistency.
            validation_directions = [
                compute_validation_descent_direction(
                    self.model, self.tokenizer, state_t, df_trust,
                    batch_size=self.benign_cfg.batch_size, device=self.device,
                )
                for df_trust in self.trust_dfs
            ]
            score_matrix = consistency_matrix(client_deltas, validation_directions, eps=self.agg_cfg.tc_lora_eps)
            kwargs["score_matrix"] = score_matrix
            kwargs["eps"] = self.agg_cfg.tc_lora_eps
        else:
            raise ValueError(f"FederatedLoRAExperiment: mechanism '{mechanism}' không được hỗ trợ.")

        return run_aggregator(mechanism, client_deltas, **kwargs)

    def run(self) -> Tuple[Dict[str, torch.Tensor], List[Dict]]:
        start_round = 0
        if self.checkpoint_path is not None and os.path.exists(self.checkpoint_path):
            ckpt = torch.load(self.checkpoint_path, map_location="cpu")
            self.lora_state = ckpt["lora_state"]
            self.round_logs = ckpt["round_logs"]
            start_round = ckpt["next_round"]
            print(
                f"[phase2:{self.agg_cfg.mechanism}] tìm thấy checkpoint tại {self.checkpoint_path} "
                f"-> tiếp tục từ round {start_round + 1}/{self.agg_cfg.num_rounds} "
                f"(đã có {len(self.round_logs)} round)"
            )
            if start_round >= self.agg_cfg.num_rounds:
                print(f"[phase2:{self.agg_cfg.mechanism}] checkpoint cho thấy nhánh ĐÃ HOÀN TẤT -- bỏ qua, dùng lại luôn.")
                return self.lora_state, self.round_logs

        t_branch_start = time.perf_counter()
        print(
            f"[phase2:{self.agg_cfg.mechanism}] bắt đầu nhánh: {self.agg_cfg.num_rounds} round"
            + (f" (tiếp tục từ round {start_round + 1})" if start_round > 0 else "")
        )
        for t in range(start_round, self.agg_cfg.num_rounds):
            self._run_one_round(t)
            if self.checkpoint_path is not None:
                os.makedirs(os.path.dirname(self.checkpoint_path) or ".", exist_ok=True)
                torch.save(
                    {"lora_state": self.lora_state, "round_logs": self.round_logs, "next_round": t + 1},
                    self.checkpoint_path,
                )

        elapsed = time.perf_counter() - t_branch_start
        print(
            f"[phase2:{self.agg_cfg.mechanism}] hoàn tất nhánh ({len(self.round_logs)} round đã chạy, "
            f"mất {elapsed:.1f}s = {elapsed / 60:.1f} phút lần chạy này)"
        )
        return self.lora_state, self.round_logs
