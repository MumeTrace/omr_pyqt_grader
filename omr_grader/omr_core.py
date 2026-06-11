# 文件路径: omr_pyqt_grader/omr_core.py
# 功能: OMR 图像识别与评分核心算法

import json
import os
from typing import Tuple, Optional

import cv2
import numpy as np


class OMRGrader:
    """OMR 答题卡识别与评分器。

    完整的 OMR 流程:
        图像预处理 → 自适应阈值 → 边缘检测 → 定位点检测
        → 透视变换校正 → ROI 提取 → 形态学去噪
        → 黑色像素统计 → 多特征融合判定 → 置信度计算
    """

    # ---------- 阈值常量 ----------
    FILL_THRESHOLD = 0.30        # 填涂判定阈值（黑色像素占比）
    UNCERTAIN_GAP = 0.10         # 最大值与次大值差距阈值
    CLAHE_CLIP = 2.0             # CLAHE 对比度限制
    CLAHE_TILE = 8               # CLAHE 网格大小
    ADAPTIVE_BLOCK = 21          # 自适应阈值块大小
    ADAPTIVE_C = 10              # 自适应阈值常数

    def __init__(self, config_path: str):
        """加载模板配置文件。

        参数:
            config_path: template_config.json 的路径
        """
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.template_w = self.config["template"]["width"]
        self.template_h = self.config["template"]["height"]
        self.questions = self.config["questions"]

        # 模板四个角的标准坐标（用于透视变换的目标点）
        cm = self.config.get("corner_markers", {})
        self.template_corners = np.array([
            [cm.get("top_left", [0, 0])[0], cm.get("top_left", [0, 0])[1]],
            [cm.get("top_right", [self.template_w, 0])[0], cm.get("top_right", [self.template_w, 0])[1]],
            [cm.get("bottom_left", [0, self.template_h])[0], cm.get("bottom_left", [0, self.template_h])[1]],
            [cm.get("bottom_right", [self.template_w, self.template_h])[0], cm.get("bottom_right", [self.template_w, self.template_h])[1]],
        ], dtype=np.float32)

        # 透视变换目标点（左上、右上、左下、右下）
        self.dst_points = np.array([
            [0, 0],
            [self.template_w, 0],
            [0, self.template_h],
            [self.template_w, self.template_h],
        ], dtype=np.float32)

    # ==================== 配置加载 / 重载 ====================

    def reload_config(self, config_path: str):
        """重新加载配置文件（用于运行时切换模板配置 profile）。

        重新初始化所有与配置相关的内部状态：
        template_w, template_h, questions, dst_points, corner_markers。
        不影响算法阈值常量。
        """
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.template_w = self.config["template"]["width"]
        self.template_h = self.config["template"]["height"]
        self.questions = self.config["questions"]

        cm = self.config.get("corner_markers", {})
        self.template_corners = np.array([
            [cm.get("top_left", [0, 0])[0], cm.get("top_left", [0, 0])[1]],
            [cm.get("top_right", [self.template_w, 0])[0], cm.get("top_right", [self.template_w, 0])[1]],
            [cm.get("bottom_left", [0, self.template_h])[0], cm.get("bottom_left", [0, self.template_h])[1]],
            [cm.get("bottom_right", [self.template_w, self.template_h])[0], cm.get("bottom_right", [self.template_w, self.template_h])[1]],
        ], dtype=np.float32)

        self.dst_points = np.array([
            [0, 0],
            [self.template_w, 0],
            [0, self.template_h],
            [self.template_w, self.template_h],
        ], dtype=np.float32)

    # ==================== 模板尺寸自适应 ====================

    def rescale_to_template(self, new_w: int, new_h: int):
        """将内部 ROI 坐标按比例缩放到新模板尺寸。

        当老师上传的模板图片尺寸与配置文件不一致时调用，
        自动按比例缩放所有题目的选项坐标，无需手动修改配置文件。

        参数:
            new_w: 新模板图片宽度（像素）
            new_h: 新模板图片高度（像素）
        """
        old_w, old_h = self.template_w, self.template_h
        if old_w == new_w and old_h == new_h:
            return  # 尺寸未变，无需缩放

        sx = new_w / old_w
        sy = new_h / old_h

        # 更新模板尺寸
        self.template_w = new_w
        self.template_h = new_h

        # 更新透视变换目标点
        self.dst_points = np.array([
            [0, 0],
            [self.template_w, 0],
            [0, self.template_h],
            [self.template_w, self.template_h],
        ], dtype=np.float32)

        # 缩放所有题目的 ROI 坐标
        for q_cfg in self.questions:
            for opt_name, roi in q_cfg["options"].items():
                roi["x"] = int(round(roi["x"] * sx))
                roi["y"] = int(round(roi["y"] * sy))
                roi["w"] = int(round(roi["w"] * sx))
                roi["h"] = int(round(roi["h"] * sy))

        # 缩放 corner_markers（如果配置中存在）
        cm = self.config.get("corner_markers", {})
        for key in cm:
            cm[key][0] = int(round(cm[key][0] * sx))
            cm[key][1] = int(round(cm[key][1] * sy))

    # ==================== 图像加载 ====================

    @staticmethod
    def load_image(image_path: str) -> np.ndarray:
        """加载图片，兼容中文路径（不使用 cv2.imread）。"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片文件不存在: {image_path}")
        with open(image_path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"无法解码图片: {image_path}")
        return img

    # ==================== 图像预处理 ====================

    def _preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """图像预处理: 灰度化 → 高斯去噪 → CLAHE 直方图均衡化 → 自适应阈值二值化。

        返回:
            (gray, equalized, binary) 三个图像
        """
        # 1. 灰度化
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 2. 高斯模糊去噪
        denoised = cv2.GaussianBlur(gray, (5, 5), 0)

        # 3. CLAHE 直方图均衡化（增强对比度）
        clahe = cv2.createCLAHE(clipLimit=self.CLAHE_CLIP, tileGridSize=(self.CLAHE_TILE, self.CLAHE_TILE))
        equalized = clahe.apply(denoised)

        # 4. 自适应阈值二值化（黑底白字，便于轮廓检测）
        binary = cv2.adaptiveThreshold(
            equalized, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            self.ADAPTIVE_BLOCK,
            self.ADAPTIVE_C,
        )

        return gray, equalized, binary

    # ==================== 答题卡定位点检测 ====================

    def _detect_card_corners(self, binary: np.ndarray) -> np.ndarray:
        """检测答题卡的四个角点（定位点/边框角）。

        策略:
            1. 在四个角落区域搜寻轮廓，找到定位标记
            2. 若不足 4 个点，尝试找最大的四边形轮廓
            3. 兜底使用图片四个角
        """
        h, w = binary.shape
        corner_size = min(w, h) // 5  # 角落区域大小

        # 四个角落的 ROI 区域
        corner_regions = [
            (0, 0, corner_size, corner_size),                               # 左上
            (w - corner_size, 0, corner_size, corner_size),                 # 右上
            (0, h - corner_size, corner_size, corner_size),                 # 左下
            (w - corner_size, h - corner_size, corner_size, corner_size),   # 右下
        ]

        # 查找所有轮廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        corner_points = []
        for rx, ry, rw, rh in corner_regions:
            # 筛选位于该角落区域的轮廓
            region_contours = []
            for cnt in contours:
                M = cv2.moments(cnt)
                if M["m00"] <= 0:
                    continue
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
                    region_contours.append(cnt)

            if region_contours:
                # 取该角落面积最大的轮廓作为定位点
                best = max(region_contours, key=cv2.contourArea)
                M = cv2.moments(best)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    corner_points.append([cx, cy])

        if len(corner_points) >= 4:
            return np.array(corner_points[:4], dtype=np.float32)

        # --- 策略 2: 尝试找最大四边形轮廓 ---
        contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)
        for cnt in contours_sorted[:15]:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                # 确保面积合理（至少占图片 30%）
                if cv2.contourArea(approx) > w * h * 0.3:
                    return approx.reshape(4, 2).astype(np.float32)

        # --- 策略 3: 兜底使用图片四角 ---
        return np.array([
            [0, 0], [w, 0], [0, h], [w, h]
        ], dtype=np.float32)

    # ==================== 透视变换 ====================

    def _order_points(self, pts: np.ndarray) -> np.ndarray:
        """将四个点排序为 [左上, 右上, 左下, 右下]。
        排序依据: sum 最小=左上, sum 最大=右下; diff(y-x) 最小=右上, 最大=左下。
        """
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]   # 左上
        rect[3] = pts[np.argmax(s)]   # 右下
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # 右上
        rect[2] = pts[np.argmax(diff)]  # 左下
        return rect

    def _perspective_correct(self, img: np.ndarray, src_pts: np.ndarray) -> np.ndarray:
        """对图片做透视变换，校正到标准模板尺寸。"""
        src_ordered = self._order_points(src_pts)
        M = cv2.getPerspectiveTransform(src_ordered, self.dst_points)
        warped = cv2.warpPerspective(img, M, (self.template_w, self.template_h))
        return warped

    # ==================== 填涂分析 ====================

    def _analyze_fill(self, roi: np.ndarray) -> dict:
        """分析单个选项 ROI 的填涂状态。

        多特征融合:
            1. 黑色像素占比 (black_ratio)
            2. 最大连通域面积占比 (connected_ratio)
            3. 中心区域填涂密度 (center_density)

        返回:
            dict: 包含各项特征值和二值化后的 ROI 图像
        """
        if roi.size == 0:
            return {"black_ratio": 0, "connected_ratio": 0, "center_density": 0, "binary": None}

        # Otsu 二值化（填涂为白色，背景为黑色）
        _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 形态学开闭运算去噪
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

        total = roi.size

        # 特征 1: 黑色像素占比
        black_pixels = cv2.countNonZero(cleaned)
        black_ratio = black_pixels / total

        # 特征 2: 最大连通域面积占比
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]  # 排除背景(label=0)
            max_area = np.max(areas) if len(areas) > 0 else 0
            connected_ratio = max_area / total
        else:
            connected_ratio = 0.0

        # 特征 3: 中心区域密度（排除边缘噪声）
        h, w = roi.shape
        cy1, cy2 = h // 4, 3 * h // 4
        cx1, cx2 = w // 4, 3 * w // 4
        center = cleaned[cy1:cy2, cx1:cx2]
        center_total = center.size
        center_black = cv2.countNonZero(center) if center_total > 0 else 0
        center_density = center_black / center_total if center_total > 0 else 0.0

        return {
            "black_ratio": round(float(black_ratio), 4),
            "connected_ratio": round(float(connected_ratio), 4),
            "center_density": round(float(center_density), 4),
            "binary": cleaned,
        }

    # ==================== 答题判定 ====================

    def _determine_answer(self, ratios: dict, details: dict) -> dict:
        """根据四个选项的填涂比例判定最终答案。

        判定规则（按文档要求）:
            - 全部 < 0.30           → UNANSWERED（未填涂）
            - 一个明显最高          → 该选项
            - 多个 >= 0.30          → MULTI（多选）
            - 最大值与次大值差 < 0.10 → UNCERTAIN（不确定，需复核）

        返回:
            dict: {answer, confidence, flag, ratios, details}
        """
        if not ratios:
            return {"answer": "?", "confidence": 0.0, "flag": "ERROR", "ratios": {}}

        opts = list(ratios.keys())
        vals = np.array(list(ratios.values()))

        # 按值降序排列
        sorted_idx = np.argsort(vals)[::-1]
        sorted_opts = [opts[i] for i in sorted_idx]
        sorted_vals = vals[sorted_idx]

        max_val = float(sorted_vals[0])
        second_val = float(sorted_vals[1]) if len(sorted_vals) > 1 else 0.0

        # 找出所有超过阈值的选项
        filled = [opts[i] for i in range(len(opts)) if vals[i] >= self.FILL_THRESHOLD]

        # 情况 1: 无有效填涂
        if len(filled) == 0:
            return {
                "answer": "?",
                "confidence": 0.0,
                "flag": "UNANSWERED",
                "filled_options": [],
                "ratios": {o: round(float(v), 3) for o, v in ratios.items()},
            }

        # 情况 2: 多选
        if len(filled) > 1:
            return {
                "answer": "MULTI",
                "confidence": 0.0,
                "flag": "MULTI",
                "filled_options": filled,
                "ratios": {o: round(float(v), 3) for o, v in ratios.items()},
            }

        # 情况 3: 仅一个选项超过阈值，检查置信度
        gap = max_val - second_val

        if gap < self.UNCERTAIN_GAP:
            # 最大值不够突出，标记为不确定
            confidence = max(0.0, gap / self.UNCERTAIN_GAP)
            return {
                "answer": sorted_opts[0],
                "confidence": round(float(confidence), 2),
                "flag": "UNCERTAIN",
                "filled_options": filled,
                "ratios": {o: round(float(v), 3) for o, v in ratios.items()},
            }

        # 情况 4: 明确答案
        confidence = min(1.0, max_val / 0.60)
        return {
            "answer": sorted_opts[0],
            "confidence": round(float(confidence), 2),
            "flag": "OK",
            "filled_options": filled,
            "ratios": {o: round(float(v), 3) for o, v in ratios.items()},
        }

    # ==================== 检测主流程 ====================

    def detect_answers(self, image_path: str) -> dict:
        """检测学生答题卡中所有题目的答案。

        完整流程:
            加载 → 预处理 → 定位点检测 → 透视校正 → ROI 分析 → 答案判定

        参数:
            image_path: 学生答题卡图片路径

        返回:
            dict: {
                "questions": {题号: 判定结果},
                "warped_image": 透视校正后的灰度图 (numpy array),
                "annotated_image": 标注了检测结果的彩色图 (numpy array),
            }
        """
        # 1. 加载图片
        img = self.load_image(image_path)

        # 2. 预处理
        gray, equalized, binary = self._preprocess(img)

        # 3. 检测答题卡角点
        src_pts = self._detect_card_corners(binary)

        # 4. 透视变换校正
        warped_gray = self._perspective_correct(gray, src_pts)
        # 同时校正彩色图用于标注
        warped_color = self._perspective_correct(img, src_pts)

        # 5. 逐题检测
        questions_result = {}
        for q_cfg in self.questions:
            q_id = q_cfg["id"]
            option_ratios = {}
            option_details = {}

            for opt_name, roi in q_cfg["options"].items():
                x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
                # 边界保护
                y2, x2 = min(y + h, self.template_h), min(x + w, self.template_w)
                roi_gray = warped_gray[y:y2, x:x2]
                fill_info = self._analyze_fill(roi_gray)
                option_ratios[opt_name] = fill_info["black_ratio"]
                option_details[opt_name] = fill_info

            answer_info = self._determine_answer(option_ratios, option_details)
            questions_result[q_id] = answer_info

        # 6. 生成标注图
        annotated = self._draw_annotations(warped_color, questions_result)

        return {
            "questions": questions_result,
            "warped_image": warped_gray,
            "annotated_image": annotated,
        }

    # ==================== 标注可视化 ====================

    def _draw_annotations(self, warped_color: np.ndarray, questions_result: dict) -> np.ndarray:
        """在透视校正后的彩色图上标注检测结果。

        绿色 = 正常识别, 红色 = 多选/未填, 黄色 = 不确定
        """
        annotated = warped_color.copy()

        for q_cfg in self.questions:
            q_id = q_cfg["id"]
            info = questions_result.get(q_id, {})
            flag = info.get("flag", "ERROR")
            answer = info.get("answer", "?")

            # 颜色映射
            color_map = {
                "OK": (0, 200, 0),          # 绿色
                "MULTI": (0, 0, 255),       # 红色
                "UNANSWERED": (0, 0, 255),  # 红色
                "UNCERTAIN": (0, 200, 255), # 黄色
                "ERROR": (0, 0, 255),       # 红色
            }
            color = color_map.get(flag, (0, 0, 255))

            # 画选项框
            for opt_name, roi in q_cfg["options"].items():
                x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
                thickness = 2
                if opt_name == answer:
                    thickness = 3  # 识别到的选项加粗
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)

            # 选择题号和答案（动态取第一个选项作为标注基准位置）
            first_roi = next(iter(q_cfg["options"].values()))
            text_x = first_roi["x"] - 50
            text_y = first_roi["y"] + first_roi["h"] // 2 + 5
            label = f"Q{q_id}:{answer}"
            cv2.putText(annotated, label, (max(5, text_x), text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return annotated

    # ==================== 评分 ====================

    def grade(self, student_answers: dict, standard_answers: dict) -> dict:
        """将学生答案与标准答案比对评分。

        参数:
            student_answers: detect_answers() 返回的 questions 字典
            standard_answers: {题号: 正确选项}，如 {1: "A", 2: "C", ...}

        返回:
            dict: {
                "score": 得分(百分制整数),
                "correct": 正确题数,
                "total": 总题数,
                "wrong_questions": [错题题号列表],
                "review_questions": [需复核题号列表],
            }
        """
        total = len(standard_answers)
        correct = 0
        wrong_qs = []
        review_qs = []

        for q_id, std_ans in standard_answers.items():
            if q_id not in student_answers:
                wrong_qs.append(q_id)
                continue

            info = student_answers[q_id]
            student_ans = info["answer"]

            if student_ans == std_ans and info["flag"] == "OK":
                correct += 1
            else:
                wrong_qs.append(q_id)

            if info["flag"] in ("UNCERTAIN", "MULTI", "UNANSWERED"):
                review_qs.append(q_id)

        score = round(correct / total * 100) if total > 0 else 0

        return {
            "score": score,
            "correct": correct,
            "total": total,
            "wrong_questions": sorted(wrong_qs),
            "review_questions": sorted(review_qs),
        }
