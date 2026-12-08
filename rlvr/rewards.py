"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _completion_texts(completions):
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    texts = []
    for completion in completions:
        if (not isinstance(completion, list) or len(completion) != 1
                or not isinstance(completion[0], dict)
                or not isinstance(completion[0].get("content"), str)):
            raise ValueError("Mỗi completion phải có đúng một message content dạng str.")
        texts.append(completion[0]["content"])
    return texts


def _validate_token_ids(ids):
    if (not isinstance(ids, list)
            or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in ids)):
        raise ValueError("completion_ids phải là list token ID không âm.")


def _max_len(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_len phải là số nguyên dương.")
    return value


def _eos_ids(kwargs):
    eos = set()
    single = kwargs.get("eos_token_id")
    many = kwargs.get("eos_token_ids")
    if single is not None:
        if isinstance(single, bool) or not isinstance(single, int) or single < 0:
            raise ValueError("eos_token_id không hợp lệ.")
        eos.add(single)
    if many is not None:
        if not isinstance(many, list):
            raise ValueError("eos_token_ids phải là list hoặc None.")
        for token in many:
            if isinstance(token, bool) or not isinstance(token, int) or token < 0:
                raise ValueError("eos_token_ids chứa token không hợp lệ.")
            eos.add(token)
    return eos


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    texts = _completion_texts(completions)
    if not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("answer và completion_ids phải là list.")
    if len(texts) != len(answer) or len(texts) != len(completion_ids):
        raise ValueError("Độ dài batch không khớp.")
    max_len = _max_len(kwargs.get("max_len", 128))
    eos = _eos_ids(kwargs)
    scores = []
    for text, target, ids in zip(texts, answer, completion_ids):
        if not isinstance(target, str):
            raise ValueError("Mỗi đáp án phải là str.")
        _validate_token_ids(ids)
        truncated = len(ids) >= max_len and not eos.intersection(ids)
        scores.append(verify_final_line(text, target, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    return [0.1 if parse_final_line(text) is not None else 0.0
            for text in _completion_texts(completions)]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    max_len = _max_len(max_len)
    if isinstance(cache, bool) or not isinstance(cache, int) or not 1 <= cache <= max_len:
        raise ValueError("cache phải thuộc [1, max_len].")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")
    start = max_len - cache
    scores = []
    for ids in completion_ids:
        _validate_token_ids(ids)
        length = len(ids)
        if length <= start:
            scores.append(0.0)
        elif length >= max_len:
            scores.append(-1.0)
        else:
            scores.append(-float(length - start) / cache)
    return scores
