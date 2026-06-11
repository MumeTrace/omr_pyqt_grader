# 文件路径: omr_pyqt_grader/answer_parser.py
# 功能: 解析老师手动输入的标准答案字符串，支持动态选项集合


def parse_answer(answer_text: str, valid_options=None) -> dict:
    """将答案字符串解析为 {题号: 选项} 的字典。

    示例:
        parse_answer("ACDB")  →  {1: "A", 2: "C", 3: "D", 4: "B"}
        parse_answer("ACEB", ["A","B","C","D","E"])  →  {1: "A", 2: "C", 3: "E", 4: "B"}

    参数:
        answer_text:    答案字符串，只包含允许的选项字母
        valid_options:  允许的选项列表，默认为 ["A", "B", "C", "D"]
                        可传入 ["A","B","C","D","E"] 或 ["A","B","C","D","E","F"] 等

    返回:
        dict: {题号(int): 选项(str, 大写)}

    异常:
        ValueError: 输入为空、包含非法字符、或 valid_options 无效
    """
    if valid_options is None:
        valid_options = ["A", "B", "C", "D"]

    # 构建合法字符集合（大写）
    valid_set = set(o.upper() for o in valid_options)

    if not answer_text or not answer_text.strip():
        raise ValueError("答案不能为空")

    # 移除空白字符，统一转大写
    cleaned = answer_text.strip().upper().replace(" ", "").replace("\n", "").replace("\t", "")

    if not cleaned:
        raise ValueError("答案不能为空")

    # 检查是否只包含有效选项字母
    invalid_chars = []
    for ch in cleaned:
        if ch not in valid_set:
            invalid_chars.append(ch)

    if invalid_chars:
        unique_invalid = list(dict.fromkeys(invalid_chars))  # 去重保序
        allowed_str = "、".join(sorted(valid_set))
        raise ValueError(
            f"答案包含非法选项：{', '.join(unique_invalid)}。\n"
            f"当前试卷只允许：{allowed_str}"
        )

    result = {}
    for i, ch in enumerate(cleaned, start=1):
        result[i] = ch

    return result
