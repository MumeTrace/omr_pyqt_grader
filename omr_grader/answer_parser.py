# 文件路径: omr_pyqt_grader/omr_grader/answer_parser.py
# 功能: 解析老师手动输入的标准答案字符串，支持单选和多选


def parse_answer(answer_text: str, valid_options=None) -> dict:
    """将答案字符串解析为 {题号: 选项} 的字典。

    支持两种格式:
      1. 连续字符串（单选）: "ACDB" → {1:"A", 2:"C", 3:"D", 4:"B"}
      2. 分隔符格式（含多选）: "A,C,DB,AB" → {1:"A", 2:"C", 3:"DB", 4:"AB"}
         分隔符支持: 逗号(,)、空格、分号(;)

    参数:
        answer_text:    答案字符串
        valid_options:  允许的选项列表，默认 ["A","B","C","D"]

    返回:
        dict: {题号(int): 选项(str, 大写，多选时为排好序的拼接如 "AC")}
    """
    if valid_options is None:
        valid_options = ["A", "B", "C", "D"]

    valid_set = set(o.upper() for o in valid_options)

    if not answer_text or not answer_text.strip():
        raise ValueError("答案不能为空")

    raw = answer_text.strip().upper()

    # 检测是否为分隔符格式（含逗号、分号、或连续空格）
    has_delim = any(c in raw for c in (",", ";")) or "  " in raw

    if has_delim:
        # 分隔符格式: 按逗号/分号拆分，每段一题
        import re
        parts = re.split(r"[,;]+", raw)
        parts = [p.strip().replace(" ", "") for p in parts if p.strip()]
        result = {}
        for i, part in enumerate(parts, start=1):
            # 排序多选选项（如 "CA" → "AC"）
            sorted_part = "".join(sorted(part))
            # 校验
            for ch in part:
                if ch not in valid_set:
                    allowed_str = "、".join(sorted(valid_set))
                    raise ValueError(
                        f"第 {i} 题答案 '{part}' 包含非法选项 '{ch}'。\n"
                        f"当前试卷只允许: {allowed_str}"
                    )
            result[i] = sorted_part
        return result
    else:
        # 连续字符串格式（兼容旧版）: 每个字符一题
        cleaned = "".join(raw.split())
        result = {}
        for i, ch in enumerate(cleaned, start=1):
            if ch not in valid_set:
                allowed_str = "、".join(sorted(valid_set))
                raise ValueError(
                    f"答案包含非法选项: '{ch}'。\n"
                    f"当前试卷只允许: {allowed_str}"
                )
            result[i] = ch
        return result
