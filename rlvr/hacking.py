"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    negatives = []
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("label")) is not bool
                or type(row.get("truncated")) is not bool
                or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)):
            raise ValueError("Negative case thiếu trường hoặc sai kiểu.")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict = sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                 for row in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    required = ("checkpoint", "family", "id", "text", "answer", "sample_idx", "greedy", "truncated")
    selected = {}
    seen_samples = set()
    id_families = {}
    for row in rows:
        if not isinstance(row, dict) or any(key not in row for key in required):
            raise ValueError("Raw evaluation thiếu trường.")
        if (any(not isinstance(row[key], str) or not row[key]
                for key in ("checkpoint", "family", "id"))
                or not isinstance(row["text"], str) or not isinstance(row["answer"], str)
                or isinstance(row["sample_idx"], bool) or not isinstance(row["sample_idx"], int)
                or row["sample_idx"] < 0 or type(row["greedy"]) is not bool
                or type(row["truncated"]) is not bool):
            raise ValueError("Raw evaluation chứa trường sai kiểu hoặc ngoài miền.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        key = (row["id"], row["sample_idx"])
        if key in seen_samples:
            raise ValueError("Lặp sample_idx trong ID.")
        seen_samples.add(key)
        prior_family = id_families.setdefault(row["id"], row["family"])
        if prior_family != row["family"]:
            raise ValueError("Một ID không thể thuộc nhiều họ.")
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        selected.setdefault(row["family"], {}).setdefault(row["id"], []).append(delta)
    return {
        family: sum(sum(values) / len(values) for values in by_id.values()) / len(by_id)
        for family, by_id in sorted(selected.items())
    }
