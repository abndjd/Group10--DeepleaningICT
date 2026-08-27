"""Week 1: thử rule trên câu minh họa, không đọc dataset/test."""

import json
import random
import re

RULE_VERSION = "draft-v0.1"
NOISE_TYPES = {
    "repeated_characters",
    "teencode_abbreviation",
    "emoji_punctuation",
}


def find_candidates(text, allowed_words):
    candidates = []
    for match in re.finditer(r"\S+", text):
        word = match.group().rstrip(".,!?;:")
        # Chỉ nhận nguyên từ trong danh sách cho phép.
        # Token có số, URL hoặc email không vượt qua isalpha().
        if word.isalpha() and word in allowed_words:
            candidates.append((match.start(), match.start() + len(word), word))
    return candidates


def perturb_text(text, noise_type, seed=42, allowed_words=(), mapping=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text phải là chuỗi không rỗng")
    if noise_type not in NOISE_TYPES:
        raise ValueError("noise_type không được hỗ trợ")

    rng = random.Random(seed)
    edit = None

    if noise_type == "repeated_characters":
        candidates = find_candidates(text, allowed_words)
        if candidates:
            start, end, word = rng.choice(candidates)
            replacement = word + word[-1] * rng.randint(1, 2)
            edit = (start, end, word, replacement)

    elif noise_type == "teencode_abbreviation":
        mapping = {} if mapping is None else mapping
        candidates = find_candidates(text, mapping)
        if candidates:
            start, end, word = rng.choice(candidates)
            replacement = mapping[word]
            if not isinstance(replacement, str) or not replacement.strip():
                raise ValueError("Từ thay thế phải là chuỗi không rỗng")
            if replacement != word:
                edit = (start, end, word, replacement)

    elif noise_type == "emoji_punctuation":
        # Bản nháp chỉ lặp dấu ! cuối câu; chưa sửa/thêm emoji.
        stripped = text.rstrip()
        if stripped.endswith("!"):
            start = len(stripped) - 1
            edit = (start, start + 1, "!", "!!")

    noisy_text = text
    edit_info = None
    if edit is not None:
        start, end, old, new = edit
        noisy_text = text[:start] + new + text[end:]
        edit_info = {"start": start, "end": end, "old": old, "new": new}

    return {
        "original_text": text,
        "perturbed_text": noisy_text,
        "noise_type": noise_type,
        "seed": seed,
        "rule_version": RULE_VERSION,
        "changed": noisy_text != text,
        "review_status": "pending_review" if edit else "skipped",
        "edit": edit_info,
    }


if __name__ == "__main__":
    # Câu tự viết và cấu hình minh họa, chưa phải rule được nhóm duyệt.
    demos = [
        perturb_text("Áo đẹp!", "repeated_characters", allowed_words={"đẹp"}),
        perturb_text("Áo không chật.", "teencode_abbreviation", mapping={"không": "ko"}),
        perturb_text("Áo đẹp!", "emoji_punctuation"),
    ]
    for result in demos:
        print(json.dumps(result, ensure_ascii=False, indent=2))