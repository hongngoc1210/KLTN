"""Deterministic, non-LLM evaluation for Layer-4 repair outputs."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from difflib import SequenceMatcher

from qa_models.tasks.layer4.labels import REPAIR_ACTIONS

Tokenizer = Callable[[str], list[str]]
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def default_tokenize(text: str) -> list[str]:
    """Syllable/word + separate punctuation tokenization (keeps VnCoreNLP '_' intact)."""
    return _TOKEN_RE.findall(normalize_text(text))


def _tokenize(text: str, tokenizer: Tokenizer | None = None) -> list[str]:
    normalized = normalize_text(text)
    if tokenizer is None:
        return _TOKEN_RE.findall(normalized)
    return list(tokenizer(normalized))


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _f_beta(precision: float, recall: float, beta: float = 0.5) -> float:
    beta2 = beta * beta
    return _safe_div((1 + beta2) * precision * recall, beta2 * precision + recall)


def _levenshtein(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def preservation(source: str, output: str) -> float:
    left, right = normalize_text(source), normalize_text(output)
    return max(1.0 - _levenshtein(left, right) / max(len(left), 1), 0.0)


def _edits(source: str, target: str, *, tokenizer: Tokenizer | None = None) -> set[tuple]:
    source_tokens = _tokenize(source, tokenizer)
    target_tokens = _tokenize(target, tokenizer)
    edits = set()
    for tag, i1, i2, j1, j2 in SequenceMatcher(
        None, source_tokens, target_tokens, autojunk=False
    ).get_opcodes():
        if tag != "equal":
            edits.add((tag, i1, i2, tuple(target_tokens[j1:j2])))
    return edits


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1))


def _op_precision_recall(
    good: Counter, predicted: Counter, gold: Counter
) -> tuple[float, float]:
    pred_total = sum(predicted.values())
    gold_total = sum(gold.values())
    if pred_total == 0 and gold_total == 0:
        return 1.0, 1.0
    good_total = sum(good.values())
    return _safe_div(good_total, pred_total), _safe_div(good_total, gold_total)


def _sari(
    source: str,
    prediction: str,
    reference: str,
    *,
    tokenizer: Tokenizer | None = None,
) -> tuple[float, float, float, float]:
    """EASSE-compatible single-reference SARI using multiset n-grams (n=1..4)."""
    source_tokens = _tokenize(source, tokenizer)
    prediction_tokens = _tokenize(prediction, tokenizer)
    reference_tokens = _tokenize(reference, tokenizer)
    add_scores, keep_scores, delete_scores = [], [], []
    for n in range(1, 5):
        source_n = _ngrams(source_tokens, n)
        prediction_n = _ngrams(prediction_tokens, n)
        reference_n = _ngrams(reference_tokens, n)

        predicted_add, gold_add = prediction_n - source_n, reference_n - source_n
        predicted_keep, gold_keep = prediction_n & source_n, reference_n & source_n
        predicted_delete, gold_delete = source_n - prediction_n, source_n - reference_n

        add_p, add_r = _op_precision_recall(predicted_add & gold_add, predicted_add, gold_add)
        keep_p, keep_r = _op_precision_recall(predicted_keep & gold_keep, predicted_keep, gold_keep)
        del_p, _ = _op_precision_recall(predicted_delete & gold_delete, predicted_delete, gold_delete)

        add_scores.append(_f_beta(add_p, add_r, beta=1.0))
        keep_scores.append(_f_beta(keep_p, keep_r, beta=1.0))
        delete_scores.append(del_p)
    add, keep, delete = (sum(values) / 4 for values in (add_scores, keep_scores, delete_scores))
    return (add + keep + delete) / 3, add, keep, delete


def _rouge_l(prediction: str, reference: str, *, tokenizer: Tokenizer | None = None) -> float:
    left = _tokenize(prediction, tokenizer)
    right = _tokenize(reference, tokenizer)
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, 1):
            current.append(previous[index - 1] + 1 if token == other
                           else max(previous[index], current[-1]))
        previous = current
    lcs = previous[-1]
    precision, recall = _safe_div(lcs, len(left)), _safe_div(lcs, len(right))
    return _safe_div(2 * precision * recall, precision + recall)


def _action_metrics(examples, predictions) -> dict:
    per_class = {}
    gold_counts = Counter()
    predicted_counts = Counter()
    true_positive = Counter()
    label_to_idx = {label: idx for idx, label in enumerate(REPAIR_ACTIONS)}
    matrix = [[0] * len(REPAIR_ACTIONS) for _ in REPAIR_ACTIONS]
    missing_by_gold = Counter()
    correct = total = 0
    for example, prediction in zip(examples, predictions, strict=True):
        predicted = {} if prediction.parse_error or prediction.repairs is None else {
            row.span_id: row.repair_action for row in prediction.repairs
        }
        for gold in example.gold_repairs:
            total += 1
            gold_counts[gold.repair_action] += 1
            action = predicted.get(gold.span_id)
            if action in REPAIR_ACTIONS:
                predicted_counts[action] += 1
                matrix[label_to_idx[gold.repair_action]][label_to_idx[action]] += 1
            else:
                missing_by_gold[gold.repair_action] += 1
            if action == gold.repair_action:
                correct += 1
                true_positive[action] += 1
    f1_values = []
    for label in REPAIR_ACTIONS:
        precision = _safe_div(true_positive[label], predicted_counts[label])
        recall = _safe_div(true_positive[label], gold_counts[label])
        f1 = _safe_div(2 * precision * recall, precision + recall)
        f1_values.append(f1)
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1,
                            "support": gold_counts[label]}
    return {
        "accuracy": _safe_div(correct, total),
        "macro_f1": sum(f1_values) / len(REPAIR_ACTIONS),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(REPAIR_ACTIONS),
            "matrix": matrix,
            "parse_error_or_missing": {label: missing_by_gold[label] for label in REPAIR_ACTIONS},
        },
        "support": total,
    }


def _summarize_edits(tp: int, fp: int, fn: int, by_type: dict[str, dict[str, int]]) -> dict:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    per_type = {}
    for name, counts in by_type.items():
        p = _safe_div(counts["tp"], counts["tp"] + counts["fp"])
        r = _safe_div(counts["tp"], counts["tp"] + counts["fn"])
        per_type[name] = {**counts, "precision": p, "recall": r, "f0_5": _f_beta(p, r)}
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f0_5": _f_beta(precision, recall),
        "per_type": per_type,
    }


def repair_metrics(examples, predictions, *, tokenizer: Tokenizer | None = None) -> dict:
    if len(examples) != len(predictions):
        raise ValueError("Prediction count does not match examples")
    for example, prediction in zip(examples, predictions, strict=True):
        if example.example_id != prediction.example_id:
            raise ValueError(f"Prediction id mismatch for {example.example_id!r}")

    parse_errors = sum(prediction.parse_error for prediction in predictions)
    exact_all = exact_error = exact_clean = 0
    error_count = clean_count = 0
    preservation_error: list[float] = []
    preservation_clean: list[float] = []
    gold_preservation: list[float] = []
    sari_rows: list[tuple[float, float, float, float]] = []
    rouge_rows: list[float] = []
    tp_all = fp_all = fn_all = 0
    tp_err = fp_err = fn_err = 0
    edit_by_type_all = {name: {"tp": 0, "fp": 0, "fn": 0} for name in ("M", "R", "U")}
    edit_by_type_err = {name: {"tp": 0, "fp": 0, "fn": 0} for name in ("M", "R", "U")}
    changed_tp = changed_fp = changed_fn = changed_tn = 0
    tag_map = {"insert": "M", "replace": "R", "delete": "U"}

    for example, prediction in zip(examples, predictions, strict=True):
        valid = not prediction.parse_error and prediction.fixed_answer is not None
        predicted = normalize_text(prediction.fixed_answer) if valid else None
        source_norm = normalize_text(example.answer)
        reference_norm = normalize_text(example.fixed_answer)
        exact = int(valid and predicted == reference_norm)
        exact_all += exact
        if example.is_error:
            error_count += 1
            exact_error += exact
            gold_preservation.append(preservation(source_norm, reference_norm))
        else:
            clean_count += 1
            exact_clean += exact

        gold_edits = _edits(source_norm, reference_norm, tokenizer=tokenizer)
        if not valid:
            fn_all += len(gold_edits)
            if example.is_error:
                fn_err += len(gold_edits)
            for edit in gold_edits:
                edit_type = tag_map[edit[0]]
                edit_by_type_all[edit_type]["fn"] += 1
                if example.is_error:
                    edit_by_type_err[edit_type]["fn"] += 1
            if not example.is_error:
                fp_all += 1  # specified representative clean-sample parse penalty on D_all
                preservation_clean.append(0.0)
            else:
                preservation_error.append(0.0)
                sari_rows.append((0.0, 0.0, 0.0, 0.0))
                rouge_rows.append(0.0)
            predicted_changed = None
        else:
            predicted_edits = _edits(source_norm, predicted, tokenizer=tokenizer)
            matching = gold_edits & predicted_edits
            excess = predicted_edits - gold_edits
            missed = gold_edits - predicted_edits
            tp_all += len(matching)
            fp_all += len(excess)
            fn_all += len(missed)
            if example.is_error:
                tp_err += len(matching)
                fp_err += len(excess)
                fn_err += len(missed)
            for bucket, edits in (("tp", matching), ("fp", excess), ("fn", missed)):
                for edit in edits:
                    edit_type = tag_map[edit[0]]
                    edit_by_type_all[edit_type][bucket] += 1
                    if example.is_error:
                        edit_by_type_err[edit_type][bucket] += 1
            score = preservation(source_norm, predicted)
            (preservation_error if example.is_error else preservation_clean).append(score)
            if example.is_error:
                sari_rows.append(_sari(source_norm, predicted, reference_norm, tokenizer=tokenizer))
                rouge_rows.append(_rouge_l(predicted, reference_norm, tokenizer=tokenizer))
            predicted_changed = predicted != source_norm

        if predicted_changed is None:
            # Parse failures are always wrong for behavioral detection.
            if example.is_error:
                changed_fn += 1
            else:
                changed_fp += 1
        elif predicted_changed and example.is_error:
            changed_tp += 1
        elif predicted_changed:
            changed_fp += 1
        elif example.is_error:
            changed_fn += 1
        else:
            changed_tn += 1

    behavior_precision = _safe_div(changed_tp, changed_tp + changed_fp)
    behavior_recall = _safe_div(changed_tp, changed_tp + changed_fn)
    unchanged_precision = _safe_div(changed_tn, changed_tn + changed_fn)
    unchanged_recall = _safe_div(changed_tn, changed_tn + changed_fp)
    changed_f1 = _f_beta(behavior_precision, behavior_recall, beta=1.0)
    unchanged_f1 = _f_beta(unchanged_precision, unchanged_recall, beta=1.0)
    edit_error = _summarize_edits(tp_err, fp_err, fn_err, edit_by_type_err)
    edit_all = _summarize_edits(tp_all, fp_all, fn_all, edit_by_type_all)
    direct_scope = bool(examples) and all(example.input_mode == "direct" for example in examples)
    sari_columns = list(zip(*sari_rows)) if sari_rows else [(), (), (), ()]
    result = {
        "num_examples": len(examples), "num_error_examples": error_count,
        "num_clean_examples": clean_count, "parse_error_count": parse_errors,
        "parse_error_rate": _safe_div(parse_errors, len(examples)),
        "correction_accuracy": _safe_div(exact_all, len(examples)),
        "correction_accuracy_error": _safe_div(exact_error, error_count),
        "correction_accuracy_clean": _safe_div(exact_clean, clean_count),
        "edit": edit_all if direct_scope else edit_error,
        "edit_error": edit_error,
        "edit_all": edit_all,
        "sari_error": {
            "sari": _safe_div(sum(sari_columns[0]), len(sari_columns[0])),
            "add_f1": _safe_div(sum(sari_columns[1]), len(sari_columns[1])),
            "keep_f1": _safe_div(sum(sari_columns[2]), len(sari_columns[2])),
            "delete_precision": _safe_div(sum(sari_columns[3]), len(sari_columns[3])),
        },
        "rouge_l_error": _safe_div(sum(rouge_rows), len(rouge_rows)),
        "preservation_error": _safe_div(sum(preservation_error), len(preservation_error)),
        "preservation_clean": _safe_div(sum(preservation_clean), len(preservation_clean)),
        "gold_preservation_error": _safe_div(sum(gold_preservation), len(gold_preservation)),
        "changed_detection": {
            "accuracy": _safe_div(changed_tp + changed_tn, len(examples)),
            "precision": behavior_precision, "recall": behavior_recall,
            "f1": changed_f1,
            "changed_f1": changed_f1,
            "unchanged_f1": unchanged_f1,
            "macro_f1": (changed_f1 + unchanged_f1) / 2,
            "tp": changed_tp, "fp": changed_fp, "fn": changed_fn, "tn": changed_tn,
        },
    }
    if any(example.requires_actions for example in examples):
        result["action"] = _action_metrics(examples, predictions)
    return result


def validation_metrics(examples, predictions, *, tokenizer: Tokenizer | None = None) -> dict[str, float]:
    """Select checkpoint by Edit F0.5 on D_err (gold-span) or full D (direct)."""
    metrics = repair_metrics(examples, predictions, tokenizer=tokenizer)
    result = {
        "edit_f0_5": float(metrics["edit"]["f0_5"]),
        "edit_f0_5_error": float(metrics["edit_error"]["f0_5"]),
        "edit_f0_5_all": float(metrics["edit_all"]["f0_5"]),
        "sari": float(metrics["sari_error"]["sari"]),
        "correction_accuracy": float(metrics["correction_accuracy_error"]),
        "parse_error_rate": float(metrics["parse_error_rate"]),
    }
    if "action" in metrics:
        result["action_macro_f1"] = float(metrics["action"]["macro_f1"])
    return result
