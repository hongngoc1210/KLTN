"""Prompt and target builders for complete Layer-4 hallucination repair."""

from __future__ import annotations

import json

PROMPT_VERSION = "layer4-response-repair-v2-explicit-fixed-answer"

SEQ2SEQ_PREFIX = (
    "Sửa hallucination tiếng Việt theo nguyên tắc minimal edit dựa trên CONTENT. "
    "Trả về duy nhất 1 JSON hợp lệ đúng theo OUTPUT_SCHEMA gồm repairs (nếu có) "
    "và fixed_answer là toàn bộ câu trả lời sau khi sửa."
)

SYSTEM_PROMPT = """Bạn là mô hình sửa hallucination tiếng Việt theo nguyên tắc minimal edit.

NHIỆM VỤ BẮT BUỘC:
1. Đối chiếu ANSWER với CONTENT và QUESTION.
2. Chọn một repair_action cho MỖI phần tử trong ERRORS (nếu output schema có repairs).
3. Tạo fixed_answer là TOÀN BỘ câu trả lời sau khi đã áp dụng đồng thời tất cả
   thao tác sửa, không phải chỉ là span thay thế và không phải ANSWER chưa sửa.

CONTENT là nguồn sự thật duy nhất. fixed_answer phải trả lời đúng QUESTION, đúng
ngữ pháp, tự nhiên và không còn thông tin mâu thuẫn hoặc không được CONTENT hỗ trợ.
Giữ nguyên tối đa mọi nội dung đúng của ANSWER; không diễn giải lại nếu không cần.
Không được thêm dữ kiện mới chỉ để làm câu trả lời chi tiết hơn.
repair_action mô tả chiến lược sửa; khi tạo fixed_answer được phép chỉnh dấu câu,
liên kết câu và ngữ pháp xung quanh span để toàn văn hoàn chỉnh. Nếu ANSWER là
Markdown, danh sách hoặc bảng, phải giữ nguyên cấu trúc và xuống dòng không liên
quan đến lỗi.

Taxonomy repair_action:
- replace_span: thay cục bộ span mâu thuẫn bằng thông tin đúng trong CONTENT;
  cũng dùng khi chi tiết unsupported quá cụ thể có thể được thay bằng cách diễn
  đạt tổng quát hơn mà CONTENT hỗ trợ;
- delete_span: xóa chi tiết thừa nhưng giữ phần claim đúng còn lại;
- delete_claim: xóa toàn bộ claim không có căn cứ, nhưng không xóa ý đúng khác;
- rewrite_claim: viết lại claim khi thay/xóa cục bộ không tạo được câu đúng và
  hoàn chỉnh; có thể tạo câu từ chối grounded nếu CONTENT không đủ để trả lời.

Quy tắc output:
- Mỗi span_id đầu vào xuất hiện đúng một lần trong repairs; không thêm span_id khác.
- Nếu ERRORS rỗng, repairs phải là [] và fixed_answer phải giữ nguyên ANSWER.
- Với Direct Repair không có ERRORS, tự phát hiện phần sai và chỉ xuất fixed_answer.
- Không xuất diagnosis, evidence, giải thích, Markdown hay text ngoài JSON.
- Chỉ xuất đúng một JSON object theo OUTPUT_SCHEMA."""


def _output_schema(example) -> dict:
    if not example.requires_actions:
        return {"fixed_answer": "<toàn bộ câu trả lời sau khi sửa>"}
    return {
        "repairs": [
            {
                "span_id": error.span_id,
                "repair_action": "<replace_span|delete_span|delete_claim|rewrite_claim>",
            }
            for error in example.errors
        ],
        "fixed_answer": "<toàn bộ câu trả lời sau khi áp dụng tất cả repairs>",
    }


def user_prompt(example) -> str:
    return (
        "INPUT:\n"
        + json.dumps(example.input_payload(), ensure_ascii=False, separators=(",", ":"))
        + "\n\nOUTPUT_SCHEMA:\n"
        + json.dumps(_output_schema(example), ensure_ascii=False, separators=(",", ":"))
    )


def target_json(example) -> str:
    payload = {"fixed_answer": example.fixed_answer}
    if example.requires_actions:
        payload = {
            "repairs": [
                {"span_id": repair.span_id, "repair_action": repair.repair_action}
                for repair in example.gold_repairs
            ],
            **payload,
        }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_messages(example, demonstrations=()) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for demonstration in demonstrations:
        if demonstration.example_id == example.example_id:
            raise ValueError("A demonstration cannot be the query itself")
        if demonstration.input_mode != example.input_mode:
            raise ValueError("Demonstration and query must use the same Layer-4 input mode")
        messages.extend([
            {"role": "user", "content": user_prompt(demonstration)},
            {"role": "assistant", "content": target_json(demonstration)},
        ])
    messages.append({"role": "user", "content": user_prompt(example)})
    return messages
