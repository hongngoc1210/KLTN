# Layer 4: Hallucination Repair

Layer 4 xử lý **một response hoàn chỉnh mỗi mẫu**. Input mặc định (`span_only`):

```json
{
  "content": "...",
  "question": "...",
  "answer": "...",
  "errors": [{"span_id": 0, "span": "..."}]
}
```

Output:

```json
{
  "repairs": [{"span_id": 0, "repair_action": "replace_span"}],
  "fixed_answer": "..."
}
```

Mẫu sạch có `errors=[]`, `repairs=[]`, và target `fixed_answer=answer`. Tất cả
span trong một answer được xử lý chung; code không nhân một response thành nhiều
mẫu. Offset chỉ được suy ra để kiểm tra dữ liệu và không đưa vào prompt.

## Input modes

Đặt `model.params.input_mode` trong TOML:

- `span_only`: content + question + answer + span (mặc định GĐ1).
- `direct`: bỏ errors; output chỉ có `fixed_answer`.
- `span_evidence`: thêm evidence cho từng span.
- `full_guided`: thêm evidence và diagnosis.
- `full_guided_no_action`: full guided nhưng output chỉ có `fixed_answer`.

Không trường input nào chứa response label, claim label, question type, gold
action hay gold fixed answer.

## Chạy

Từ thư mục `src`:

```bash
python qa_models/main.py --config-file qa_models/configs/layer4/vit5_base.toml --stage all
python qa_models/main.py --config-file qa_models/configs/layer4/mt5_base.toml --stage all
python qa_models/main.py --config-file qa_models/configs/layer4/qwen35_4b_zero_shot.toml --stage evaluate
python qa_models/main.py --config-file qa_models/configs/layer4/qwen35_4b_qlora.toml --stage all
python qa_models/main.py --config-file qa_models/configs/layer4/no_edit.toml --stage evaluate
```

Giai đoạn standalone có đúng 8 cấu hình trong kế hoạch: No-Edit, ViT5, mT5,
Qwen zero-shot/four-shot/QLoRA và Gemma zero-shot/four-shot. Với No-Edit,
`repair_action` và Action Macro-F1 là N/A.

`metrics.json` báo Correction Accuracy (error/clean), Edit P/R/F0.5,
Levenshtein Preservation, changed/unchanged detection và Action Macro-F1 khi
cấu hình có sinh action. `predictions.json` giữ raw output, trạng thái parse,
prediction và gold để chạy thêm SARI/ROUGE/BERTScore/bootstrap ngoại tuyến.
Để nối với output các tầng trước, mỗi row còn lưu `source_example_id`,
`input_errors` đúng như tín hiệu thực sự đưa cho model, và `span_mapping` ánh xạ
`span_id` của Layer 4 sang `span_index`/`span_offset` mà Layer 3 sử dụng.

Parser kiểm schema nghiêm ngặt: thiếu/thừa key, action ngoài taxonomy, span_id
thiếu/trùng/thừa hoặc fixed answer rỗng đều là parse error. Parse error không
fallback về answer gốc và được giữ trong mẫu số metric.
