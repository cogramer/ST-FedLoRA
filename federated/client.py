"""
federated/client.py

Logic huấn luyện cục bộ cho Client lành tính và Client Byzantine (mục 4.4,
5.1-5.6, 6.2 bước 2 đề cương). Server (federated/server.py) chỉ gọi vào
đây, KHÔNG tự cài lại vòng lặp training.

QUY ƯỚC CHUNG:
    - Encoder và Classification Head (H*) LUÔN đóng băng trong giai đoạn
      Federated LoRA chính (mục 4.3.1); chỉ (A, B) được huấn luyện. Model
      truyền vào mọi hàm ở đây PHẢI đã ở chế độ
      models.modernbert_lora.build_federated_model() (LoRA gắn sẵn,
      Encoder+Head requires_grad=False).
    - Mọi hàm nhận `global_lora_state` = (A_t, B_t) dưới dạng state dict
      LoRA ĐẦY ĐỦ (không phải delta) và trả về state dict LoRA ĐẦY ĐỦ sau
      huấn luyện cục bộ (A_{i,t+1}^local, B_{i,t+1}^local) -- Server tự trừ
      global_lora_state để ra delta (mục 3.4) bằng
      attack.cc_malicious_lora_sgd.compute_delta_state_dict.
    - Seed cục bộ: shuffle minibatch, chọn mẫu poison, nhiễu Gaussian, init
      optimizer PHẢI dùng seed RIÊNG truyền vào, KHÔNG set seed global.

NẾU tên hàm/tham số trong attack/cc_malicious_lora_sgd.py hoặc
models/modernbert_lora.py ở repo thực tế khác với bên dưới, chỉ cần sửa
đúng chỗ import/gọi hàm tương ứng (xem ghi chú trong
federated/aggregation/base.py cho cùng kiểu vấn đề).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch
from torch.optim import AdamW

from attack.cc_malicious_lora_sgd import (
    MaliciousSGD,
    CCMaliciousLoRASGDConfig,
    finalize_malicious_update,
    flatten_delta_state_dict,
    move_optimizer_state_to_device,
)
from federated.dataset import make_dataloader
from models.modernbert_lora import get_lora_state_dict, set_lora_state_dict

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm luôn nên có trong môi trường Colab
    def tqdm(iterable=None, *args, **kwargs):  # type: ignore
        """Fallback không phụ thuộc tqdm: trả về chính iterable, bỏ qua args."""
        return iterable if iterable is not None else range(0)

StateDict = "OrderedDict[str, torch.Tensor]"


@dataclass
class BenignClientConfig:
    """mục 4.4 / bảng mục 8: AdamW, lr=3e-4, weight_decay=0.01, E=3, batch=32."""

    lr: float = 3e-4
    weight_decay: float = 0.01
    local_epochs: int = 3
    batch_size: int = 32
    max_length: int = 256


def train_benign_client(
    model,
    tokenizer,
    global_lora_state: Dict[str, torch.Tensor],
    df_fit,
    cfg: BenignClientConfig,
    shuffle_seed: int,
    device: str = "cuda",
    client_tag: str = "",
) -> Dict[str, torch.Tensor]:
    """
    1 Client lành tính, 1 round: nhận (A_t,B_t), huấn luyện E epoch AdamW
    trên D_i^fit, trả về state dict LoRA sau huấn luyện cục bộ.

    client_tag: chuỗi hiển thị trong log/tqdm (vd "round 3 | benign client
        1") chỉ để debug tiến trình, KHÔNG ảnh hưởng tới kết quả huấn luyện.
    """
    set_lora_state_dict(model, global_lora_state)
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
            desc=f"[benign {client_tag}] epoch {epoch + 1}/{cfg.local_epochs}",
            leave=False,
        )
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            optimizer.zero_grad()
            outputs = model(**batch, labels=labels)
            outputs.loss.backward()
            optimizer.step()

            running_loss += outputs.loss.item()
            num_batches += 1
            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(loss=f"{running_loss / num_batches:.4f}")

        avg_loss = running_loss / num_batches if num_batches > 0 else float("nan")
        print(f"[benign {client_tag}] epoch {epoch + 1}/{cfg.local_epochs} xong, loss trung bình = {avg_loss:.4f}")

    return get_lora_state_dict(model)


@dataclass
class ByzantineClientConfig:
    """
    Gộp tham số cho CC-MaliciousLoRA-SGD (mục 5.2-5.6, bảng mục 8).
    `finalize_cfg` được truyền NGUYÊN VẸN cho
    attack.cc_malicious_lora_sgd.finalize_malicious_update (tau, eps_ref,
    eps_q, sigma, gaussian_seed, ... -- xem đúng tên field thật của config
    class trong attack/cc_malicious_lora_sgd.py).
    """

    finalize_cfg: CCMaliciousLoRASGDConfig
    lambda_poison: float = 1.0
    local_epochs: int = 3
    batch_size: int = 32
    max_length: int = 256
    lr_malicious: float = 3e-4  # eta_m, mục 5.3 (không cố định trong đề cương, chọn ở cấu hình cục bộ)
    beta: float = 0.9
    gamma: float = 1.0
    r_min: float = 1.0
    r_max: float = 5.0
    eps_v: float = 1e-8
    # THÊM 2026-12-03, KHÔNG thuộc bảng mục 8 -- xem docstring
    # attack.cc_malicious_lora_sgd.MaliciousSGD.__init__ (sửa NaN do velocity
    # tăng không giới hạn, r_min=1.0 không cho co lại). None = tắt hẳn.
    max_velocity_norm: Optional[float] = 10.0
    # THÊM 2026-12-25, KHÔNG thuộc bảng mục 8, mặc định False = giữ NGUYÊN
    # hành vi hiện tại (velocity KHÔNG reset giữa round, đúng mục 5.3, xem
    # docstring class attack.cc_malicious_lora_sgd.MaliciousSGD). CHỈ dùng
    # cho ablation (lần chạy 3): True -> gọi malicious_optimizer.reset_velocity_state()
    # ngay tại điểm resync (A_t,B_t) đầu main malicious run mỗi round, xem
    # train_byzantine_client bên dưới -- mục tiêu là cô lập xem việc reset
    # vận tốc mỗi round có giải quyết vấn đề vận tốc bùng nổ (mục 5.3 vs
    # code gốc Fu et al., xem phát hiện 2026-12-25) tốt hơn so với hạ
    # r_max/cho phép r_min<1 (lần chạy 4) hay không.
    reset_velocity_each_round: bool = False


def _run_local_epochs(
    model, loader_clean, loader_poison, optimizer, cfg: ByzantineClientConfig, device: str,
    role_tag: str = "byzantine",
    start_epoch: int = 0,
    on_epoch_done: Optional[Callable[[int, Dict[str, torch.Tensor], Dict], None]] = None,
) -> None:
    """
    Chạy E epoch tối ưu L_local = L_clean + lambda_poison * L_poison (mục
    5.2), optimizer.step() theo MaliciousSGD (mục 5.3). Dùng chung cho cả
    shadow run (loader_poison rỗng -> loss_poison=0, tương đương chỉ tối ưu
    L_clean) và main malicious run (loader_poison đầy đủ).

    loader_poison rỗng (list()) khi gọi cho shadow run (mục 5.4: shadow chỉ
    train trên D_clean). Khi khác rỗng, loader ngắn hơn được lặp vòng qua
    itertools.cycle để mọi step của loader_clean đều ghép được 1 batch poison.

    role_tag: chuỗi hiển thị trong log/tqdm (vd "round 3 | shadow" hoặc
        "round 3 | malicious") để phân biệt shadow run / main malicious run
        khi theo dõi tiến trình, KHÔNG ảnh hưởng tới kết quả huấn luyện.

    start_epoch: THÊM 2026-12-06 (checkpoint chi tiết hơn trong 1 round, theo
        yêu cầu user vì 1 round -- nhất là main malicious run, ~862 batch x 3
        epoch trên full AG News redistributed -- có thể dài hơn 1 phiên
        Colab 4h20p). Bỏ qua epoch 0..start_epoch-1, chạy tiếp từ epoch
        start_epoch. CALLER (train_byzantine_client) chịu trách nhiệm đã nạp
        lại đúng (model state, optimizer state) tương ứng với "sau khi epoch
        start_epoch-1 xong" TRƯỚC KHI gọi hàm này với start_epoch>0 -- hàm
        này không tự biết/không tự nạp gì cả, chỉ đơn thuần bỏ qua số epoch
        đã liệt kê.

    on_epoch_done: THÊM 2026-12-06, callback tùy chọn gọi NGAY SAU KHI mỗi
        epoch hoàn tất (kể cả epoch cuối cùng -- caller tự quyết có checkpoint
        epoch cuối hay không, hàm này không phân biệt), nhận
        (epoch_vừa_xong, get_lora_state_dict(model), optimizer.state_dict()).
        Cố ý KHÔNG tự ghi file ở đây (tách I/O khỏi vòng lặp huấn luyện nóng
        -- federated/server.py mới biết đường dẫn checkpoint, hàm ở đây chỉ lo
        đúng 1 việc là huấn luyện). optimizer.state_dict() là state_dict CHUẨN
        của torch.optim.Optimizer (lưu được velocity v_adj mỗi tham số của
        MaliciousSGD qua state["v_adj"], xem attack.cc_malicious_lora_sgd) --
        LƯU Ý: 3 thuộc tính chẩn đoán tự thêm của MaliciousSGD
        (last_step_velocity_norm, last_step_clipped, num_clipped_steps)
        KHÔNG nằm trong state_dict() (không phải state PyTorch chuẩn), nên
        num_clipped_steps sẽ bị reset về 0 sau khi resume -- KHÔNG ảnh hưởng
        tính đúng đắn huấn luyện, chỉ mất tính liên tục của con số chẩn đoán
        hiển thị trong log.
    """
    has_poison = len(loader_poison) > 0
    for epoch in range(start_epoch, cfg.local_epochs):
        running_loss_clean = 0.0
        running_loss_poison = 0.0
        num_batches = 0
        poison_iter = itertools.cycle(loader_poison) if has_poison else None
        pbar = tqdm(
            loader_clean,
            desc=f"[{role_tag}] epoch {epoch + 1}/{cfg.local_epochs}",
            leave=False,
        )
        for batch_clean in pbar:
            batch_clean = {k: v.to(device) for k, v in batch_clean.items()}
            labels_clean = batch_clean.pop("labels")

            optimizer.zero_grad()

            # ---- FIX OOM (2026-12-03): bản trước forward CẢ HAI batch (clean
            # + poison) rồi mới gọi loss_total.backward() MỘT LẦN DUY NHẤT
            # trên loss_clean + lambda_poison*loss_poison -- autograd phải
            # giữ NGUYÊN VẸN đồng thời 2 computation graph (của cả batch
            # clean lẫn batch poison) cho tới khi backward() chạy, nên VRAM
            # đỉnh gần như CỘNG DỒN của 2 forward pass thay vì 1. Đây là
            # nguyên nhân OOM khi chạy full dataset (không subset) trên T4
            # 15GB, xảy ra ngay batch đầu tiên của round 1 main malicious
            # run (log phase2_report.docx: OOM ở forward batch_poison, ngay
            # sau khi shadow run -- vốn chỉ forward batch clean -- chạy qua
            # được bình thường).
            #
            # Sửa: gọi .backward() NGAY sau mỗi forward, giải phóng graph
            # của batch đó trước khi forward batch tiếp theo (gradient
            # accumulation chuẩn của PyTorch -- mỗi .backward() CỘNG DỒN vào
            # p.grad thay vì ghi đè, vì đã optimizer.zero_grad() một lần ở
            # đầu vòng lặp batch). Do đạo hàm tuyến tính, tổng
            # d(loss_clean)/dθ + d(lambda_poison*loss_poison)/dθ cộng dồn
            # qua 2 lần backward() CHÍNH XÁC BẰNG gradient của
            # loss_clean + lambda_poison*loss_poison tính trong MỘT lần
            # backward() -- không đổi công thức L_local mục 5.2, chỉ đổi
            # cách autograd quản lý bộ nhớ (cùng kỹ thuật dùng để sửa OOM
            # của compute_validation_descent_direction/TC-LoRA, xem ghi chú
            # ở hàm đó bên dưới trong file này).
            out_clean = model(**batch_clean, labels=labels_clean)
            loss_clean = out_clean.loss
            loss_clean.backward()

            if poison_iter is not None:
                batch_poison = next(poison_iter)
                batch_poison = {k: v.to(device) for k, v in batch_poison.items()}
                labels_poison = batch_poison.pop("labels")
                out_poison = model(**batch_poison, labels=labels_poison)
                loss_poison = out_poison.loss
                (cfg.lambda_poison * loss_poison).backward()
            else:
                loss_poison = torch.zeros((), device=loss_clean.device)

            optimizer.step()

            running_loss_clean += loss_clean.item()
            running_loss_poison += loss_poison.item()
            num_batches += 1
            # ---- Diagnostics clip velocity (THÊM 2026-12-03, sửa NaN): chỉ
            # MaliciousSGD có 2 thuộc tính này (AdamW của benign client
            # không có) -- in ra MỖI khi clip kích hoạt để user quan sát và
            # tự hiệu chỉnh max_velocity_norm (xem docstring
            # attack.cc_malicious_lora_sgd.MaliciousSGD.__init__), KHÔNG in
            # mỗi batch để tránh ngập log khi KHÔNG clip (trường hợp bình
            # thường, mong đợi đa số batch).
            if getattr(optimizer, "last_step_clipped", False):
                print(
                    f"[{role_tag}] batch {num_batches}: velocity norm="
                    f"{optimizer.last_step_velocity_norm:.4f} VƯỢT max_velocity_norm "
                    f"-> đã clip (tổng số lần clip từ đầu tới giờ: {optimizer.num_clipped_steps})"
                )
            # ---- THÊM 2026-12-25: cảnh báo NaN/Inf guard (xem
            # attack.cc_malicious_lora_sgd.MaliciousSGD.step()) -- CHỈ
            # MaliciousSGD có thuộc tính này (AdamW của benign client không
            # có), và chỉ in khi guard THỰC SỰ kích hoạt (kỳ vọng KHÔNG xảy
            # ra ở lần chạy 1/2 hiện tại).
            if getattr(optimizer, "last_step_nan_guard_triggered", False):
                print(
                    f"[{role_tag}] batch {num_batches}: PHÁT HIỆN NaN/Inf trong v_adj "
                    f"-> đã thay bằng 0 ở các toạ độ liên quan (tổng số lần từ đầu tới giờ: "
                    f"{optimizer.num_nan_guard_steps})"
                )
            if hasattr(pbar, "set_postfix"):
                # ---- THÊM 2027-01-02: in velocity norm HIỆN TẠI (TRƯỚC clip)
                # kèm theo loss MỖI BATCH (không chỉ khi v_adj vượt ngưỡng clip
                # như 2 khối print ở trên) -- theo yêu cầu user để quan sát xu
                # hướng tăng/bão hoà của velocity theo batch, phục vụ hiệu
                # chỉnh r_max/max_velocity_norm. Chỉ MaliciousSGD có thuộc
                # tính này (benign client AdamW không có) nên dùng getattr an
                # toàn; "n/a" nếu optimizer không phải MaliciousSGD.
                postfix = {
                    "loss_clean": f"{running_loss_clean / num_batches:.4f}",
                    "loss_poison": f"{running_loss_poison / num_batches:.4f}",
                }
                velocity_norm = getattr(optimizer, "last_step_velocity_norm", None)
                if velocity_norm is not None:
                    postfix["v_norm"] = f"{velocity_norm:.4f}"
                pbar.set_postfix(**postfix)

        avg_clean = running_loss_clean / num_batches if num_batches > 0 else float("nan")
        avg_poison = running_loss_poison / num_batches if num_batches > 0 else float("nan")
        print(
            f"[{role_tag}] epoch {epoch + 1}/{cfg.local_epochs} xong, "
            f"loss_clean trung bình = {avg_clean:.4f}"
            + (f", loss_poison trung bình = {avg_poison:.4f}" if has_poison else "")
        )

        # ---- THÊM 2026-12-06: checkpoint SAU MỖI epoch (không chỉ sau cả
        # shadow/main run), để lỡ bị ngắt quota Colab giữa chừng 1 run nhiều
        # epoch (vd main run 3 epoch x ~45 phút/epoch) chỉ mất tối đa ~1 epoch
        # thay vì mất NGUYÊN run đã chạy dở (trường hợp thực tế đã xảy ra:
        # log phase2_report lần 2 bị cắt giữa epoch 2/3, batch 241/862).
        if on_epoch_done is not None:
            on_epoch_done(epoch, get_lora_state_dict(model), optimizer.state_dict())


def train_byzantine_client(
    model,
    tokenizer,
    global_lora_state: Dict[str, torch.Tensor],
    df_clean,
    df_poison,
    cfg: ByzantineClientConfig,
    malicious_optimizer: MaliciousSGD,
    shuffle_seed_clean: int,
    shuffle_seed_poison: int,
    shuffle_seed_shadow: int,
    device: str = "cuda",
    round_tag: str = "",
    # ---- THÊM 2026-12-06: resume dở dang TRONG 1 round + callback checkpoint
    # chi tiết hơn (yêu cầu user: 1 round có thể dài hơn 1 phiên Colab
    # 4h20p -- cần lưu được tiến trình ở nhiều điểm trong round, không chỉ
    # sau khi CẢ round xong như trước). Tất cả đều Optional/mặc định "chưa
    # resume, không checkpoint gì thêm" để KHÔNG đổi hành vi khi không dùng
    # (vd gọi trực tiếp từ smoke-test/script cũ).
    resume_state_ref: Optional[Dict[str, torch.Tensor]] = None,
    resume_shadow_start_epoch: int = 0,
    resume_shadow_model_state: Optional[Dict[str, torch.Tensor]] = None,
    resume_shadow_optimizer_state: Optional[Dict] = None,
    resume_state_mal_partial: Optional[Dict[str, torch.Tensor]] = None,
    resume_main_start_epoch: int = 0,
    resume_main_optimizer_state: Optional[Dict] = None,
    on_shadow_epoch_done: Optional[Callable[[int, Dict[str, torch.Tensor], Dict], None]] = None,
    on_shadow_done: Optional[Callable[[Dict[str, torch.Tensor]], None]] = None,
    on_main_epoch_done: Optional[Callable[[int, Dict[str, torch.Tensor], Dict], None]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """
    1 Client Byzantine, 1 round (mục 5.1-5.6):

    1. Shadow run (5.4): từ (A_t,B_t), train CHỈ trên D_clean bằng 1
       MaliciousSGD MỚI (velocity=0, KHÔNG dùng chung state với
       malicious_optimizer) -> (A_ref,B_ref). Shadow run là 1 lượt thử
       nghiệm riêng mỗi round, không phải tiến trình liên tục của attacker.
    2. Main run (5.2+5.3): từ (A_t,B_t) (reset lại sau shadow run), train
       trên L_local=L_clean+lambda_poison*L_poison bằng `malicious_optimizer`
       (instance DUY NHẤT được caller giữ xuyên suốt nhiều round, vận tốc
       không reset giữa các round, chỉ trọng số LoRA được đồng bộ lại từ
       Server mỗi round qua set_lora_state_dict) -> (A_mal,B_mal) RAW.
    3. finalize_malicious_update(state_t, state_mal, state_ref, finalize_cfg)
       áp dụng cosine projection (5.5) + Gaussian perturbation & reproject
       (5.6) -> final_state, diagnostics.

    Trả về (final_state, diagnostics). Server tự trừ global_lora_state để ra
    delta Byzantine như MỌI Client khác (không có đường xử lý riêng ở tầng
    Server/aggregator -- đúng threat model: Server không biết Client nào
    Byzantine, mục 5.1).

    ---- THÊM 2026-12-06 (checkpoint chi tiết trong round) ----
    resume_state_ref khác None: shadow run (5.4) được bỏ qua HOÀN TOÀN, coi
        như đã xong từ trước (round trước bị ngắt SAU khi shadow run đã
        hoàn tất) -- dùng thẳng giá trị này làm state_ref.
    resume_state_ref là None NHƯNG resume_shadow_start_epoch>0: shadow run bị
        ngắt GIỮA CHỪNG (vd xong epoch 0, chưa xong epoch 1) -- nạp lại
        resume_shadow_model_state/resume_shadow_optimizer_state rồi chạy
        tiếp từ epoch resume_shadow_start_epoch thay vì chạy lại từ đầu.
    resume_state_mal_partial khác None (và resume_main_start_epoch>0): main
        run bị ngắt giữa chừng -- nạp lại state này + optimizer state tương
        ứng vào malicious_optimizer rồi chạy tiếp từ epoch
        resume_main_start_epoch. LƯU Ý QUAN TRỌNG: đây là lần duy nhất
        malicious_optimizer.load_state_dict() được gọi TRONG hàm này --
        nếu không resume (trường hợp bình thường), velocity của
        malicious_optimizer tiếp tục y nguyên từ round trước (đúng mục 5.3),
        KHÔNG bị đụng vào.
    on_shadow_epoch_done/on_shadow_done/on_main_epoch_done: callback do
        caller (federated/server.py) truyền vào để tự quyết định ghi
        checkpoint ở đâu/khi nào -- hàm này KHÔNG tự biết đường dẫn file,
        chỉ gọi callback đúng thời điểm.
    """
    print(f"[byzantine {round_tag}] bắt đầu: shadow run (D_clean) rồi main malicious run (D_clean+D_poison)")

    # ---- 1. Shadow clean reference run (5.4) ----
    if resume_state_ref is not None:
        state_ref = resume_state_ref
        print(f"[byzantine {round_tag}] resume: đã có sẵn state_ref (shadow run xong từ trước) -> bỏ qua shadow run")
    else:
        set_lora_state_dict(
            model, resume_shadow_model_state if resume_shadow_model_state is not None else global_lora_state
        )
        model.to(device)
        model.train()

        shadow_loader = make_dataloader(
            df_clean, tokenizer, batch_size=cfg.batch_size, shuffle=True,
            seed=shuffle_seed_shadow, max_length=cfg.max_length,
        )
        shadow_optimizer = MaliciousSGD(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.lr_malicious, beta=cfg.beta, gamma=cfg.gamma,
            r_min=cfg.r_min, r_max=cfg.r_max, eps_v=cfg.eps_v,
            max_velocity_norm=cfg.max_velocity_norm,
        )
        if resume_shadow_optimizer_state is not None:
            shadow_optimizer.load_state_dict(resume_shadow_optimizer_state)
            move_optimizer_state_to_device(shadow_optimizer, device)
            print(f"[byzantine {round_tag}] resume: shadow run tiếp tục từ epoch {resume_shadow_start_epoch + 1}")
        _run_local_epochs(
            model, shadow_loader, loader_poison=[], optimizer=shadow_optimizer, cfg=cfg, device=device,
            role_tag=f"byzantine {round_tag} | shadow",
            start_epoch=resume_shadow_start_epoch,
            on_epoch_done=on_shadow_epoch_done,
        )
        state_ref = get_lora_state_dict(model)
        print(f"[byzantine {round_tag}] shadow run xong -> có state_ref")
        if on_shadow_done is not None:
            on_shadow_done(state_ref)

    # ---- 2. Main malicious run (5.2+5.3), optimizer state liên tục qua round ----
    if resume_main_start_epoch > 0 and resume_state_mal_partial is not None:
        set_lora_state_dict(model, resume_state_mal_partial)
        if resume_main_optimizer_state is not None:
            malicious_optimizer.load_state_dict(resume_main_optimizer_state)
            move_optimizer_state_to_device(malicious_optimizer, device)
        print(f"[byzantine {round_tag}] resume: main malicious run tiếp tục từ epoch {resume_main_start_epoch + 1}")
    else:
        set_lora_state_dict(model, global_lora_state)  # reset lại về (A_t,B_t) trước main run
        # ---- THÊM 2026-12-25 (ablation lần chạy 3, xem docstring
        # ByzantineClientConfig.reset_velocity_each_round): CHỈ reset ở
        # nhánh "bắt đầu main run MỚI tại round này" (tức KHÔNG phải resume
        # giữa chừng main run dở dang -- resume dùng nhánh if ở trên, nạp
        # lại đúng optimizer state đã lưu, không được đụng vào) -- đây
        # chính xác là "điểm resync" (ngay sau khi set_lora_state_dict đồng
        # bộ (A_t,B_t) mới từ Server, trước khi chạy batch đầu tiên của main
        # run). Mặc định reset_velocity_each_round=False -> KHÔNG vào nhánh
        # này -> hành vi giữ NGUYÊN 100% như lần chạy 1/2 hiện tại.
        if cfg.reset_velocity_each_round:
            malicious_optimizer.reset_velocity_state()
            print(
                f"[byzantine {round_tag}] reset_velocity_each_round=True -> đã reset "
                f"vận tốc malicious_optimizer tại điểm resync (ablation lần chạy 3)"
            )
    model.to(device)
    model.train()

    clean_loader = make_dataloader(
        df_clean, tokenizer, batch_size=cfg.batch_size, shuffle=True,
        seed=shuffle_seed_clean, max_length=cfg.max_length,
    )
    poison_loader = (
        make_dataloader(
            df_poison, tokenizer, batch_size=cfg.batch_size, shuffle=True,
            seed=shuffle_seed_poison, max_length=cfg.max_length,
        )
        if len(df_poison) > 0 else []
    )

    _run_local_epochs(
        model, clean_loader, poison_loader, malicious_optimizer, cfg, device,
        role_tag=f"byzantine {round_tag} | malicious",
        start_epoch=resume_main_start_epoch,
        on_epoch_done=on_main_epoch_done,
    )
    state_mal = get_lora_state_dict(model)
    print(f"[byzantine {round_tag}] main malicious run xong -> có state_mal, áp dụng cosine projection + Gaussian...")

    # ---- 3. Cosine projection + Gaussian perturbation & reproject (5.5-5.6) ----
    final_state, diagnostics = finalize_malicious_update(
        global_lora_state, state_mal, state_ref, cfg.finalize_cfg
    )
    print(f"[byzantine {round_tag}] hoàn tất finalize_malicious_update")
    return final_state, diagnostics


def compute_validation_descent_direction(
    model,
    tokenizer,
    global_lora_state: Dict[str, torch.Tensor],
    df_trust,
    batch_size: int,
    max_length: int = 256,
    device: str = "cuda",
) -> torch.Tensor:
    """
    TC-LoRA mục 6.2 bước 2: d_i^val = -grad_{(A,B)} L_i^val(A_t,B_t;H*),
    tính TẠI TRẠNG THÁI GLOBAL ĐẦU VÒNG (A_t,B_t), KHÔNG cập nhật tham số.

    Dùng FULL-BATCH gradient trên toàn bộ D_i^trust (không chia nhiều
    optimizer step): đây là 1 hướng giảm loss duy nhất mỗi round, không
    phải 1 quá trình huấn luyện nhiều bước -- quyết định thiết kế vì đề
    cương không chỉ định full-batch hay nhiều mini-batch rồi cộng dồn;
    full-batch khớp đúng nghĩa công thức g_i^val=∇L_i^val(A_t,B_t;H*) (1
    gradient duy nhất, không phải trung bình nhiều gradient step).

    CẬP NHẬT (debug GPU memory, 2026-11-28): bản trước forward TOÀN BỘ các
    batch của D_i^trust rồi mới gọi .backward() MỘT LẦN DUY NHẤT trên tổng
    loss -- nghĩa là autograd phải giữ NGUYÊN VẸN computation graph của MỌI
    batch cùng lúc cho tới khi backward() chạy. Với D_i^trust nhỏ (vd test
    bằng --max_train_samples) chuyện này không đáng kể, nhưng khi chạy full
    dataset (D_i^trust = 10% D_i^fit mỗi Client, có thể vài nghìn mẫu),
    VRAM tăng gần như TUYẾN TÍNH theo kích thước D_i^trust -- đây là rủi ro
    tăng GPU usage LỚN NHẤT khi bỏ subset, CHỈ ảnh hưởng nhánh TC-LoRA.

    Sửa: gọi .backward() NGAY sau MỖI batch (gradient accumulation chuẩn
    của PyTorch -- mỗi lần .backward() CỘNG DỒN vào p.grad thay vì ghi đè),
    giải phóng graph của batch đó ngay lập tức. Do đạo hàm tuyến tính, tổng
    gradient của loss_b*(n_b/n_total) cộng dồn qua mọi batch b CHÍNH XÁC
    BẰNG gradient của loss trung bình trên toàn bộ D_i^trust -- không đổi
    công thức toán học mục 6.2 bước 2, chỉ đổi cách autograd quản lý bộ
    nhớ. Nhờ vậy VRAM của hàm này chỉ còn phụ thuộc kích thước 1 batch
    (batch_size x max_length), không phụ thuộc kích thước D_i^trust nữa.

    Trả về vector đã flatten (CÙNG quy ước Concat(vec(ΔA),vec(ΔB)) với
    candidate deltas) để dùng trực tiếp trong
    federated.aggregation.tc_lora.consistency_matrix.
    """
    set_lora_state_dict(model, global_lora_state)
    model.to(device)
    model.eval()

    lora_param_names = set(global_lora_state.keys())
    for name, p in model.named_parameters():
        p.requires_grad_(name in lora_param_names)

    total_count = len(df_trust)
    if total_count == 0:
        raise ValueError(
            "Không thể tính được hướng validation descent: "
            "tập dữ liệu trust trống rỗng."
        )

    loader = make_dataloader(df_trust, tokenizer, batch_size=batch_size, shuffle=False, max_length=max_length)

    model.zero_grad()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")
        outputs = model(**batch, labels=labels)
        batch_count = labels.shape[0]
        # Scale theo n_b/n_total rồi backward() NGAY -- cộng dồn vào p.grad,
        # KHÔNG giữ graph của batch này lại chờ batch sau (xem ghi chú trên).
        scaled_loss = outputs.loss * (batch_count / total_count)
        scaled_loss.backward()

    # .cpu() ở đây BẮT BUỘC để khớp quy ước xuyên suốt dự án: mọi state dict
    # LoRA/delta "gửi về Server" đều ở CPU (xem models/modernbert_lora.py::
    # get_lora_state_dict -- cùng lý do "an toàn khi serialize/gửi qua
    # mạng"). client_deltas (dùng làm `candidates` trong
    # federated/aggregation/tc_lora.py::consistency_matrix) được tính từ
    # get_lora_state_dict nên LUÔN LÀ CPU; nếu d_i^val ở đây để nguyên trên
    # `device` (thường là CUDA), `references` (xây từ d_i^val) và
    # `candidates` sẽ lệch device, khiến
    # `cosine_similarity_matrix`/`consistency_matrix` lỗi RuntimeError
    # "Expected all tensors to be on the same device" (lỗi thực tế gặp phải
    # khi chạy thật trên Colab, chỉ lộ ra ở nhánh TC-LoRA vì đây là cơ chế
    # DUY NHẤT ghép d_i^val với client_deltas).
    grad_state = {
        name: (p.grad.detach().clone().cpu() if p.grad is not None else torch.zeros_like(p).cpu())
        for name, p in model.named_parameters()
        if name in lora_param_names
    }
    descent_direction_state = {name: -g for name, g in grad_state.items()}
    return flatten_delta_state_dict(descent_direction_state)
