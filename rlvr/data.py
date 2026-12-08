"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict
import ast
import json
import math
import re

def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError, TypeError) as error:
        raise ValueError("Biểu thức sai cú pháp.") from error

    def canonical(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return str(node.value)
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant)
                and type(node.operand.value) is int):
            return str(-node.operand.value)
        if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)]
            left, right = canonical(node.left), canonical(node.right)
            if op in ("+", "*") and right < left:
                left, right = right, left
            return f"({left}{op}{right})"
        raise ValueError("Biểu thức chứa cú pháp hoặc toán tử không được hỗ trợ.")

    if not re.fullmatch(r"[0-9\s()+*\-]+", expr, flags=re.ASCII):
        raise ValueError("Biểu thức chỉ được chứa số nguyên ASCII và toán tử hợp lệ.")
    return canonical(tree.body)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    from rlvr.prompting import prompt_hash

    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError("rows phải là list và heldout_families phải là tuple.")
    if any(not isinstance(family, str) or not family for family in heldout_families):
        raise ValueError("Tên họ held-out phải là chuỗi không rỗng.")
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    checked = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi task phải là dict.")
        if (not isinstance(row.get("id"), str) or not row["id"]
                or not isinstance(row.get("family"), str) or not row["family"]
                or not isinstance(row.get("expr"), str)
                or not isinstance(row.get("prompt"), list)
                or not isinstance(row.get("split"), str) or row["split"] not in priority
                or (row["split"] == "heldout" and row["family"] not in heldout_families)
                or any(not isinstance(message, dict)
                       or not isinstance(message.get("role"), str)
                       or not isinstance(message.get("content"), str)
                       for message in row["prompt"])):
            raise ValueError("Task thiếu trường hoặc có trường sai kiểu/giá trị.")
        try:
            effective_split = "heldout" if row["family"] in heldout_families else row["split"]
            order = (row["id"], priority[effective_split],
                     json.dumps(row, ensure_ascii=False, sort_keys=True))
            fingerprint = expr_fingerprint(row["expr"])
            prompt_digest = prompt_hash(row["prompt"])
        except (TypeError, ValueError) as error:
            raise ValueError("Task chứa biểu thức hoặc prompt không hợp lệ.") from error
        checked.append((order, row, prompt_digest, fingerprint))

    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for _, row, prompt_digest, fingerprint in sorted(checked, key=lambda item: item[0]):
        if row["id"] in seen_ids or prompt_digest in seen_prompts or fingerprint in seen_exprs:
            continue
        split = "heldout" if row["family"] in heldout_families else row["split"]
        result[split].append(row)
        seen_ids.add(row["id"])
        seen_prompts.add(prompt_digest)
        seen_exprs.add(fingerprint)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    try:
        valid_p = (not isinstance(p, bool) and isinstance(p, (int, float))
                   and math.isfinite(p) and 0 <= p <= 1)
    except OverflowError:
        valid_p = False
    if not valid_p:
        raise ValueError("p phải hữu hạn và thuộc [0, 1].")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if (isinstance(n, bool) or not isinstance(n, int) or n < 0
            or isinstance(lo, bool) or not isinstance(lo, int)
            or isinstance(hi, bool) or not isinstance(hi, int)
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Tham số chọn ID không hợp lệ.")
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    seen = set()
    eligible = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng calibration phải là dict.")
        task_id, family, count = row.get("id"), row.get("family"), row.get("c")
        if (not isinstance(task_id, str) or not task_id or task_id in seen
                or not isinstance(family, str) or not family
                or isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 8
                or ("n" in row and (type(row["n"]) is not int or row["n"] != 8))):
            raise ValueError("Dòng calibration sai hoặc ID bị lặp.")
        seen.add(task_id)
        if lo <= count <= hi:
            eligible.append(row)
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ ID đạt điều kiện.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    by_family = defaultdict(list)
    for row in eligible:
        by_family[row["family"]].append(row["id"])
    selected = []
    position = 0
    families = sorted(by_family)
    while len(selected) < n:
        for family in families:
            if position < len(by_family[family]):
                selected.append(by_family[family][position])
                if len(selected) == n:
                    break
        position += 1
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    counts = {}
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng calibration phải là dict.")
        task_id, family, count = row.get("id"), row.get("family"), row.get("c")
        if (not isinstance(task_id, str) or not task_id or task_id in counts
                or not isinstance(family, str) or not family
                or isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 8
                or ("n" in row and (type(row["n"]) is not int or row["n"] != 8))):
            raise ValueError("Dòng calibration sai hoặc ID bị lặp.")
        counts[task_id] = count
    if any(not isinstance(task_id, str) or not task_id for task_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("Danh sách ID sai hoặc có ID lặp.")
    if any(task_id not in counts for task_id in ids):
        raise ValueError("Thiếu ID trong bảng calibration.")
    if not ids:
        zero_std_prob(0.5, G)
        return 0.0
    return sum(zero_std_prob(counts[task_id] / 8, G) for task_id in ids) / len(ids)
