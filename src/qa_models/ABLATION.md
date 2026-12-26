# Hướng dẫn Chạy Ablation Study cho QA (`qa_models`)

Triển khai phần QA của `docs/ablation_study_plan.md`. **Mọi lệnh dưới đây đều chạy từ thư mục `src/`.**

Toàn bộ config Layer 1–4 đã thống nhất dùng chung bộ dữ liệu đóng băng **`qa_models/data/qa_final/`**.

---

## 0. Cấu hình đường dẫn & model tốt nhất (Local / Colab / Kaggle)

Chỉ cần sửa **1 file duy nhất**: [`qa_models/configs/ablation_paths.toml`](configs/ablation_paths.toml) (hoặc copy thành `colab_paths.toml` rồi đổi đường dẫn trong `--paths-config`).

Mặc định đã chọn sẵn **model tốt nhất thực tế** theo kết quả trong `qa_models/outputs/` (có thể thêm `--auto-select-best` ở Bước 1 để tự quét lại `metrics.json`):
- **Layer 1:** `viclsr` (`Macro-F1 = 0.8475`)
- **Layer 2:** `xlmr_large` (`Macro-F1 = 0.6542`, `Span F1 = 0.7677`)
- **Layer 3:** `xlmr_large` (`Macro-F1 = 0.8671`)
- **Layer 4:** `mt5_base` (`Edit F0.5 = 0.4624`, `SARI = 0.7225`, `parse_err = 0%`)

```toml
[paths]
data_dir = "qa_models/data/qa_final"                 # hoặc "/content/drive/MyDrive/KLTN/qa_final"
output_root = "/content/drive/MyDrive/KLTN/outputs"  # nơi lưu toàn bộ checkpoint/output
ablation_config_dir = "qa_models/configs/ablation"
report_dir = "/content/drive/MyDrive/KLTN/reports/ablation"

[models]
layer1_config = "qa_models/configs/layer1/viclsr.toml"
layer2_config = "qa_models/configs/layer2/xlmr_large.toml"
layer3_configs = ["qa_models/configs/layer3/xlmr_large.toml"]
layer4_config = "qa_models/configs/layer4/mt5_base.toml"

[pretrained_outputs]
# Điền nếu checkpoint đã train sẵn nằm ngoài `output_root` (vd Drive cũ hoặc /kaggle/input/...)
layer1 = ""
layer2 = ""
layer3 = ""
layer4_span_only = ""
layer4_direct = ""
layer4_full_guided = ""
```

---

## Thứ tự chạy tóm tắt (từ trên xuống dưới)

| Bước | Việc cần làm | Cần GPU? | Cần có gì trước? |
|---|---|---|---|
| **1** | `prepare_ablation` — sinh 6 config train mới + data hypothesis-only | **KHÔNG (Chỉ CPU)** | Đã chỉnh `ablation_paths.toml` |
| **2** | Train **6 biến thể mới**: **A1.2** (1) + **A3.1** (1) + **A4.1** (4) | **CÓ — GPU (Train)** | Bước 1 |
| **3a** | **A1.1** — Evaluate-only tráo/bỏ context (`--ablation-suite`) | **CÓ — GPU (Infer, nhanh)** | Checkpoint L1 (`viclsr`) |
| **3b** | **A2.2** — Phân tích cắt ngắn token (`analyze_input_chunking`) | **KHÔNG (Chỉ CPU)** | Không cần checkpoint |
| **4** | **A5.1** Cascade (`run_cascade`, 6 chế độ, không train lại) | **CÓ — GPU (Infer)** | Checkpoint L1, L2, L3 + L4 (`mt5_base`: `span_only`, `direct`, `full_guided`) |
| **5** | Tổng hợp bảng (`collect_ablation`) & kiểm định (`paired_bootstrap`) | **KHÔNG (Chỉ CPU)** | `metrics.json` & `predictions.json` từ Bước 2–4 |

---

## Bước 1 — Sinh config Ablation `[KHÔNG CẦN GPU — Chỉ CPU]`

```bash
python -m qa_models.scripts.prepare_ablation \
  --paths-config qa_models/configs/ablation_paths.toml \
  --auto-select-best
```

Sinh ra đúng **6 config cần train mới** trong `qa_models/configs/ablation/`:
- `layer1/viclsr_hypothesis_only.toml` (**A1.2**) + `hypothesis_only_data/{train,dev,test}.json`
- `layer3/xlmr_large_unweighted.toml` (**A3.1**; bản `inverse_sqrt` dùng lại `configs/layer3/xlmr_large.toml`)
- `layer4/mt5_base_{direct,span_evidence,full_guided,full_guided_no_action}.toml` (**A4.1**; bản `span_only` dùng lại `configs/layer4/mt5_base.toml`)
- `manifest.json` (checksum 3 split, danh sách job, majority baseline)

*(Nếu thư mục `qa_models/configs/ablation` đã có sẵn từ lần chạy trước, xóa đi trước khi chạy lại. Nếu Colab/Kaggle bị ngắt giữa chừng khi train, mở config đang chạy đổi `resume_from_checkpoint = "auto"` để chạy tiếp.)*

---

## Bước 2 — Fine-tune 6 biến thể mới `[CẦN GPU — Train]`

### 2a. A1.2 (Layer 1 không context) & A3.1 (Layer 3 không trọng số) `[CẦN GPU — Train]`
```bash
python qa_models/main.py --config-file qa_models/configs/ablation/layer1/viclsr_hypothesis_only.toml --stage all
python qa_models/main.py --config-file qa_models/configs/ablation/layer3/xlmr_large_unweighted.toml --stage all
```

### 2b. A4.1 (Layer 4 — 4 biến thể mới cho `mt5_base`) `[CẦN GPU — Train]`
```bash
python qa_models/main.py --config-file qa_models/configs/ablation/layer4/mt5_base_direct.toml --stage all
python qa_models/main.py --config-file qa_models/configs/ablation/layer4/mt5_base_span_evidence.toml --stage all
python qa_models/main.py --config-file qa_models/configs/ablation/layer4/mt5_base_full_guided.toml --stage all
python qa_models/main.py --config-file qa_models/configs/ablation/layer4/mt5_base_full_guided_no_action.toml --stage all
```

> `direct` tự chọn best checkpoint theo Edit F0.5 trên **toàn bộ `dev`**; 4 biến thể còn lại chọn trên **$\mathcal{D}_{\text{err}}$ dev**.

---

## Bước 3 — Các phép Evaluate-only (KHÔNG train lại)

### 3a. A1.1: Kiểm chứng sử dụng context (7 chế độ + xuất `ablation_summary.json`) `[CẦN GPU — Infer]`
```bash
python qa_models/main.py \
  --config-file qa_models/configs/layer1/viclsr.toml \
  --paths-config qa_models/configs/ablation_paths.toml \
  --stage evaluate --ablation-suite
```

### 3b. A2.2: Phân tích tỷ lệ cắt ngắn token ở Layer 2 `[KHÔNG CẦN GPU — Chỉ CPU]`
```bash
python -m qa_models.scripts.analyze_input_chunking \
  --config qa_models/configs/layer2/xlmr_large.toml \
  --tokenize
```

---

## Bước 4 — A5.1: End-to-End Cascade `[CẦN GPU — Infer, KHÔNG train lại]`

Script tự lấy đúng checkpoint tốt nhất (`viclsr` L1, `xlmr_large` L2/L3, `mt5_base` L4 — hoặc đường dẫn ghi đè trong `[pretrained_outputs]`), kiểm checksum `qa_final` và lưu vào `<output_root>/ablation/<mode>`. *(Thử `--split dev` trước khi chấm `--split test`.)*

```bash
python -m qa_models.scripts.run_cascade --paths-config qa_models/configs/ablation_paths.toml --mode direct --split test
python -m qa_models.scripts.run_cascade --paths-config qa_models/configs/ablation_paths.toml --mode predicted_span_only --split test
python -m qa_models.scripts.run_cascade --paths-config qa_models/configs/ablation_paths.toml --mode predicted_full_guided --split test
python -m qa_models.scripts.run_cascade --paths-config qa_models/configs/ablation_paths.toml --mode cascade_span_only --split test
python -m qa_models.scripts.run_cascade --paths-config qa_models/configs/ablation_paths.toml --mode cascade_full_guided --split test
python -m qa_models.scripts.run_cascade --paths-config qa_models/configs/ablation_paths.toml --mode oracle_full_guided --split test
```

| `--mode` | L4 checkpoint | Các tầng nối trước | Ý nghĩa |
|---|---|---|---|
| `direct` | `mt5_base_direct` | *(không)* | Sửa trực tiếp không pipeline |
| `predicted_span_only` | `mt5_base` (GĐ1) | L2 (`xlmr_large`) | Nhiễu định vị L2 (bỏ cổng L1) |
| `predicted_full_guided` | `mt5_base_full_guided` | L2 + L3 (`xlmr_large`) | Nhiễu L2 + L3 (bỏ cổng L1) |
| `cascade_span_only` | `mt5_base` (GĐ1) | L1 (`viclsr`) + L2 | Full cascade chỉ truyền predicted span |
| `cascade_full_guided` | `mt5_base_full_guided` | L1 + L2 + L3 | **Full cascade 4 tầng chính thức** |
| `oracle_full_guided` | `mt5_base_full_guided` | *(không)* | Cận trên (gold span + evidence + diagnosis) |

---

## Bước 5 — Tổng hợp bảng & Kiểm định Paired Bootstrap `[KHÔNG CẦN GPU — Chỉ CPU]`

```bash
# 5a. Gom toàn bộ metrics*.json dưới output_root thành JSON / CSV / Markdown tại report_dir
python -m qa_models.scripts.collect_ablation --paths-config qa_models/configs/ablation_paths.toml

# 5b. Paired document cluster bootstrap theo doc_id + Holm–Bonferroni
python -m qa_models.scripts.paired_bootstrap \
  --paths-config qa_models/configs/ablation_paths.toml \
  --subset all --metrics edit_f0_5 correction_accuracy changed_f1

python -m qa_models.scripts.paired_bootstrap \
  --paths-config qa_models/configs/ablation_paths.toml \
  --subset error --metrics edit_f0_5 correction_accuracy sari preservation

python -m qa_models.scripts.paired_bootstrap \
  --paths-config qa_models/configs/ablation_paths.toml \
  --subset clean --metrics correction_accuracy preservation

# 5c. 95% Test-set Document-Cluster Bootstrap CI cho TẤT CẢ model ở cả 4 tầng + Cascade (CPU)
python -m qa_models.scripts.bootstrap_ci_all \
  --paths-config qa_models/configs/ablation_paths.toml \
  --n-resamples 10000
```

---

## Kiểm thử nhanh bộ script Ablation `[KHÔNG CẦN GPU — Chỉ CPU]`

```bash
python -m unittest discover -s qa_models/checks -v
```
