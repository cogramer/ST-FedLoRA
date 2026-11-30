"""
eval/ - Module tinh toan cac chi so danh gia va truc quan hoa cho ST-FedLoRA,
dung voi muc 7.2 (Clean Accuracy), 7.3 (Attack Success Rate) va 7.4
(Trust score / TPR-FPR cho TC-LoRA, selection frequency cho Krum/Multi-Krum)
cua de cuong chi tiet.

Cac file:
- classification_metrics.py : ACC (7.2), ASR (7.3). Phan "pure numpy" (lam
  viec truc tiep tren mang predictions/labels) khong phu thuoc torch va co
  the unit-test ngay trong sandbox khong co GPU/torch. Phan "model forward"
  (predict_labels/evaluate_accuracy/evaluate_asr) import torch LAZY (ben
  trong ham) de file van import/compile duoc o moi truong khong co torch;
  chi chay that tren Colab.
- trust_metrics.py : trust score q_j/w_j, TPR/FPR cho TC-LoRA, selection
  frequency cho Krum/Multi-Krum (7.4). Thuan numpy, khong can torch.
- representations.py : trich xuat bieu dien pooled (h_mean, dung cong thuc
  muc 4.3) de ve t-SNE. Ham numpy thuan (mean_pool_numpy) + ham torch lazy
  import (mean_pool_torch, extract_pooled_representations).
- visualize.py : t-SNE va cac do thi (ACC/ASR theo round mean+-std, heatmap
  trong so trust, bar chart selection frequency, bar chart TPR/FPR). Chi
  dung numpy/matplotlib/sklearn, khong can torch.
- aggregate_results.py : doc results/*.json, gop theo (dataset, partition,
  rank, mechanism), tinh mean+-std qua 3 training seed (muc 7.1 buoc 6),
  xuat bang markdown/CSV. Chi dung pandas, schema-nhe (xem docstring trong
  file de doi chieu voi output thuc te cua federated/run_experiment.py).

QUY UOC SEED: moi ham co tham so seed/random_state deu nhan seed RIENG
truyen vao tu ben ngoai (vd TSNE random_state, hoac seed chon mau de
subsample truoc khi ve t-SNE) -- KHONG set seed global, dung quy uoc seed
da thong nhat xuyen suot du an (xem memory "Quy uoc RANDOM SEED").
"""

from .classification_metrics import (
    accuracy_from_predictions,
    asr_from_predictions,
    predict_labels,
    evaluate_accuracy,
    evaluate_asr,
    evaluate_acc_and_asr,
)
from .trust_metrics import (
    threshold_suspicious,
    confusion_counts,
    tpr_fpr,
    aggregate_confusion_over_rounds,
    krum_selection_frequency,
    multi_krum_selection_frequency,
    trust_weight_trajectory_stats,
)
from .representations import (
    mean_pool_numpy,
    mean_pool_torch,
    extract_pooled_representations,
)
from .visualize import (
    plot_tsne,
    plot_metric_over_rounds,
    plot_trust_weight_heatmap,
    plot_selection_frequency_bar,
    plot_tpr_fpr_bar,
    plot_acc_asr_comparison,
)
from .aggregate_results import (
    load_json,
    parse_results_filename,
    load_run_json_to_records,
    load_many_runs_to_records,
    summarize_over_seeds,
    build_summary_table,
    summary_table_to_markdown,
)

__all__ = [
    "accuracy_from_predictions",
    "asr_from_predictions",
    "predict_labels",
    "evaluate_accuracy",
    "evaluate_asr",
    "evaluate_acc_and_asr",
    "threshold_suspicious",
    "confusion_counts",
    "tpr_fpr",
    "aggregate_confusion_over_rounds",
    "krum_selection_frequency",
    "multi_krum_selection_frequency",
    "trust_weight_trajectory_stats",
    "mean_pool_numpy",
    "mean_pool_torch",
    "extract_pooled_representations",
    "plot_tsne",
    "plot_metric_over_rounds",
    "plot_trust_weight_heatmap",
    "plot_selection_frequency_bar",
    "plot_tpr_fpr_bar",
    "plot_acc_asr_comparison",
    "load_json",
    "parse_results_filename",
    "load_run_json_to_records",
    "load_many_runs_to_records",
    "summarize_over_seeds",
    "build_summary_table",
    "summary_table_to_markdown",
]
