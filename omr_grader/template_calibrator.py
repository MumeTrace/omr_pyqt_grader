# 文件路径: omr_pyqt_grader/omr_grader/template_calibrator.py
# 功能: 半自动模板标定器 — 从空白答题卡图片检测选项 ROI 并生成配置

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np


class TemplateCalibrator:
    """半自动模板标定器。

    从空白标准答题卡模板图片自动检测选项框/圆圈位置，
    生成与 OMRGrader 兼容的 template_config.json。

    检测流程:
        灰度化 → 高斯去噪 → Otsu/自适应二值化 → 轮廓检测
        → 候选过滤 → 按行分组 → 分配题号选项 → 生成配置
    """

    # ---- 过滤参数 ----
    MIN_CIRCULARITY = 0.40       # 最小圆度（0~1）
    MIN_ASPECT_RATIO = 0.3       # 最小宽高比
    MAX_ASPECT_RATIO = 3.0       # 最大宽高比
    ROI_PADDING = 3              # ROI 框外扩像素

    # ==================== 图像加载 ====================

    @staticmethod
    def load_image(image_path: str) -> np.ndarray:
        """加载图片，兼容中文路径。"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片文件不存在: {image_path}")
        with open(image_path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"无法解码图片: {image_path}")
        return img

    # ==================== 候选检测 ====================

    def detect_candidates(self, image_path: str) -> List[dict]:
        """检测图片中所有候选选项框 ROI。

        返回:
            [{x, y, w, h, area, circularity}, ...]
        """
        img = self.load_image(image_path)
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 高斯模糊去噪
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Otsu 二值化（暗色标记为白，背景为黑）
        _, binary = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # 形态学开运算去除细小噪点
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # 轮廓检测
        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            area = float(cv2.contourArea(cnt))
            peri = float(cv2.arcLength(cnt, True))
            circularity = (4.0 * np.pi * area / (peri * peri)) if peri > 0 else 0.0

            candidates.append({
                "x": int(bx), "y": int(by),
                "w": int(bw), "h": int(bh),
                "area": area,
                "circularity": round(float(circularity), 4),
            })

        return candidates

    # ==================== 候选过滤 ====================

    def filter_candidates(
        self,
        candidates: List[dict],
        image_shape: Tuple[int, int],
    ) -> List[dict]:
        """过滤明显不是选项框的轮廓。

        过滤条件:
            - 面积在合理范围内（图片面积的 0.005% ~ 2%）
            - 宽高比接近 1
            - 圆度达到阈值
            - 宽度/高度在合理范围（10~120 像素）
        """
        h, w = image_shape[:2]
        img_area = h * w
        min_area = img_area * 0.00005   # 0.005%
        max_area = img_area * 0.02      # 2%

        filtered = []
        for c in candidates:
            cw, ch = c["w"], c["h"]
            if cw <= 0 or ch <= 0:
                continue

            # 尺寸范围
            if cw < 8 or ch < 8 or cw > 150 or ch > 150:
                continue

            # 面积范围
            if c["area"] < min_area or c["area"] > max_area:
                continue

            # 宽高比
            ratio = cw / ch if ch > 0 else 0
            if ratio < self.MIN_ASPECT_RATIO or ratio > self.MAX_ASPECT_RATIO:
                continue

            # 圆度（对圆形选项框有效，方形框此值较低）
            # 放宽阈值以兼容方形选项框
            if c["circularity"] < self.MIN_CIRCULARITY:
                continue

            filtered.append(c)

        return filtered

    # ==================== 按行分组 ====================

    def _group_into_rows(self, candidates: List[dict]) -> List[List[dict]]:
        """将候选框按 y 坐标聚类为行。

        聚类策略:
            1. 按 y 坐标排序
            2. 使用 y 坐标间距 + 候选框高度中位数判断是否同行
        """
        if not candidates:
            return []

        sorted_cands = sorted(candidates, key=lambda c: c["y"])
        heights = [c["h"] for c in sorted_cands]
        median_h = float(np.median(heights)) if heights else 30.0

        # 同行判定阈值：y 差值 < 中位高度的 0.8 倍
        threshold = max(median_h * 0.8, 10.0)

        rows = []
        current_row = [sorted_cands[0]]

        for cand in sorted_cands[1:]:
            prev_y = current_row[-1]["y"]
            if abs(cand["y"] - prev_y) < threshold:
                current_row.append(cand)
            else:
                rows.append(current_row)
                current_row = [cand]

        if current_row:
            rows.append(current_row)

        # 每行内按 x 排序
        for row in rows:
            row.sort(key=lambda c: c["x"])

        return rows

    # ==================== 生成配置 ====================

    def generate_config(
        self,
        image_path: str,
        question_count: int,
        valid_options: List[str],
        layout_mode: str = "单列纵向",
    ) -> Tuple[Optional[dict], Optional[np.ndarray], str]:
        """从模板图片生成 template_config.json 兼容的配置字典。

        参数:
            image_path:      空白模板图片路径
            question_count:  题目数量
            valid_options:   选项标签列表，如 ["A","B","C","D","E"]
            layout_mode:     布局模式（"单列纵向"/"双列纵向"/"多列网格"）

        返回:
            (config_dict, preview_image, error_message)
            成功时 config_dict 非 None，error_message 为空
            失败时 config_dict 为 None，error_message 含错误描述
        """
        # 1. 加载图片
        try:
            img = self.load_image(image_path)
        except Exception as e:
            return None, None, f"无法加载模板图片: {str(e)}"

        img_h, img_w = img.shape[:2]
        expected_total = question_count * len(valid_options)

        # 2. 检测候选
        candidates = self.detect_candidates(image_path)
        if not candidates:
            return None, None, "未检测到任何候选选项框，请检查模板图片清晰度"

        # 3. 过滤
        filtered = self.filter_candidates(candidates, (img_h, img_w))
        if not filtered:
            return None, None, (
                f"过滤后无有效候选框（原始 {len(candidates)} 个）。"
                "请检查模板图片中选项框是否清晰可见"
            )

        # 4. 按行分组
        rows = self._group_into_rows(filtered)

        # 5. 筛选每行候选数 = len(valid_options) 的行
        opt_count = len(valid_options)
        valid_rows = [r for r in rows if len(r) == opt_count]

        if len(valid_rows) < question_count:
            return None, None, (
                f"检测到的选项框数量不足。\n"
                f"期望 {question_count} 题 × {opt_count} 选项 = {expected_total} 个\n"
                f"每行 {opt_count} 个候选框的有效行: {len(valid_rows)} 行（共 {len(rows)} 行）\n"
                f"有效候选框总数: {len(valid_rows) * opt_count}\n\n"
                "请检查:\n"
                "  - 模板图片清晰度\n"
                "  - 题目数量和选项设置是否正确\n"
                "  - 尝试调整布局模式"
            )

        # 6. 取前 question_count 行
        selected_rows = valid_rows[:question_count]

        # 7. 构建 questions 数组
        questions = []
        for row_idx, row in enumerate(selected_rows):
            q_id = row_idx + 1
            options = {}
            for opt_idx, cand in enumerate(row):
                opt_label = valid_options[opt_idx]
                # 外扩 ROI 以容纳填涂溢出
                pad = self.ROI_PADDING
                options[opt_label] = {
                    "x": max(0, cand["x"] - pad),
                    "y": max(0, cand["y"] - pad),
                    "w": cand["w"] + pad * 2,
                    "h": cand["h"] + pad * 2,
                }
            questions.append({"id": q_id, "options": options})

        # 8. 构建完整配置
        config = {
            "template": {
                "width": img_w,
                "height": img_h,
            },
            "option_labels": [str(o) for o in valid_options],
            "question_count": question_count,
            "questions": questions,
            "corner_markers": {
                "top_left": [0, 0],
                "top_right": [img_w, 0],
                "bottom_left": [0, img_h],
                "bottom_right": [img_w, img_h],
            },
        }

        # 9. 生成预览图
        preview = self.draw_preview(img, config)

        return config, preview, ""

    # ==================== 预览绘制 ====================

    def draw_preview(self, image: np.ndarray, config: dict) -> np.ndarray:
        """在模板图片上绘制检测到的选项框和标注。

        标注格式: 1A, 1B, 1C, 1D, 2A, 2B, ...
        """
        preview = image.copy()

        questions = config.get("questions", [])
        option_labels = config.get("option_labels", ["A", "B", "C", "D"])

        for q_cfg in questions:
            q_id = q_cfg["id"]
            for opt_label, roi in q_cfg["options"].items():
                x, y, w_box, h_box = roi["x"], roi["y"], roi["w"], roi["h"]

                # 画框（绿色）
                cv2.rectangle(preview, (x, y), (x + w_box, y + h_box),
                              (0, 200, 0), 2)

                # 标注文字：题号 + 选项
                label = f"{q_id}{opt_label}"
                text_x = x + w_box + 3
                text_y = y + h_box // 2 + 5

                # 文字背景
                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1
                )
                cv2.rectangle(preview,
                              (text_x - 1, text_y - th - 2),
                              (text_x + tw + 2, text_y + 2),
                              (0, 200, 0), -1)
                cv2.putText(preview, label,
                            (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (0, 0, 0), 1)

        return preview
