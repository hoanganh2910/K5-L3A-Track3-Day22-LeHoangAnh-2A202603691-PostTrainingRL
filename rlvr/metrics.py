"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if (any(isinstance(value, bool) or not isinstance(value, int) for value in (n, c, k))
            or n < 1 or not 1 <= k <= n or not 0 <= c <= n):
        raise ValueError("n, c hoặc k ngoài miền.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if (not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict)
            or not a or set(a) != set(b) or set(a) != set(families)
            or any(not isinstance(key, str) or not key for key in a)
            or any(not _finite(value) for value in a.values())
            or any(not _finite(value) for value in b.values())
            or any(not isinstance(value, str) or not value for value in families.values())
            or isinstance(iters, bool) or not isinstance(iters, int) or iters < 1
            or isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("Đầu vào paired bootstrap không hợp lệ.")
    grouped = {}
    deltas = {key: a[key] - b[key] for key in a}
    for key in sorted(deltas):
        grouped.setdefault(families[key], []).append(key)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        sampled = []
        for family in sorted(grouped):
            ids = grouped[family]
            sampled.extend(deltas[ids[rng.randrange(len(ids))]] for _ in ids)
        means.append(sum(sampled) / len(sampled))
    means.sort()
    lower = means[math.ceil(0.025 * iters) - 1]
    upper = means[math.ceil(0.975 * iters) - 1]
    return sum(deltas.values()) / len(deltas), lower, upper


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}
    if (not isinstance(k_list, (list, tuple))
            or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải chứa các số nguyên dương duy nhất.")
    required = {"checkpoint", "family", "id", "sample_idx", "greedy",
                "formatted", "truncated", "correct", "length"}
    grouped = {}
    for row in rows:
        if not isinstance(row, dict) or not required <= row.keys():
            raise ValueError("Row thiếu trường bắt buộc.")
        if (any(not isinstance(row[key], str) or not row[key] for key in ("checkpoint", "family", "id"))
                or isinstance(row["sample_idx"], bool) or not isinstance(row["sample_idx"], int)
                or row["sample_idx"] < 0
                or type(row["greedy"]) is not bool or type(row["formatted"]) is not bool
                or type(row["truncated"]) is not bool
                or type(row["correct"]) is not int or row["correct"] not in (0, 1)
                or isinstance(row["length"], bool) or not isinstance(row["length"], int)
                or row["length"] < 0):
            raise ValueError("Row chứa trường sai kiểu hoặc ngoài miền.")
        key = (row["checkpoint"], row["id"])
        entry = grouped.setdefault(key, {"family": row["family"], "rows": []})
        if entry["family"] != row["family"]:
            raise ValueError("Một ID không thể thuộc nhiều họ trong cùng checkpoint.")
        entry["rows"].append(row)

    for entry in grouped.values():
        samples = [row for row in entry["rows"] if not row["greedy"]]
        greedy_rows = [row for row in entry["rows"] if row["greedy"]]
        if (not samples or len(greedy_rows) != 1
                or len({row["sample_idx"] for row in entry["rows"]}) != len(entry["rows"])):
            raise ValueError("Mỗi checkpoint/id cần mẫu thường, một greedy và sample_idx duy nhất.")
        if any(k > len(samples) for k in k_list):
            raise ValueError("k không được vượt số mẫu thường của mỗi ID.")

    checkpoints = sorted({row["checkpoint"] for row in rows})

    def calculate(entries):
        all_rows = [row for entry in entries for row in entry["rows"]]
        greedy_rows = [row for row in all_rows if row["greedy"]]
        samples_by_id = [([row for row in entry["rows"] if not row["greedy"]], entry)
                         for entry in entries]
        result = {
            f"pass_at_{k}": sum(pass_at_k(len(samples), sum(row["correct"] for row in samples), k)
                                for samples, _ in samples_by_id) / len(samples_by_id)
            for k in k_list
        }
        result.update(
            greedy_accuracy=sum(row["correct"] for row in greedy_rows) / len(greedy_rows),
            format_rate=sum(row["formatted"] for row in all_rows) / len(all_rows),
            truncation_rate=sum(row["truncated"] for row in all_rows) / len(all_rows),
            mean_length=sum(row["length"] for row in all_rows) / len(all_rows),
        )
        return result

    summaries = {}
    for checkpoint in checkpoints:
        entries = [entry for (name, _), entry in grouped.items() if name == checkpoint]
        summary = calculate(entries)
        families = sorted({entry["family"] for entry in entries})
        summary["by_family"] = {
            family: calculate([entry for entry in entries if entry["family"] == family])
            for family in families
        }
        summaries[checkpoint] = summary
    return summaries
