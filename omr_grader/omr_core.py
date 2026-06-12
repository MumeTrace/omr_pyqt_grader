# 文件路径: omr_pyqt_grader/omr_core.py
# 功能: OMR 图像识别与评分核心算法

import json
import os
from typing import Tuple, Optional

import cv2
import numpy as np

# 调试开关：True 时在控制台打印每题各选项的 fill_score 和判定结果
DEBUG_OMR = False


class OMRGrader:
    """OMR 答题卡识别与评分器。

    完整的 OMR 流程:
        图像预处理 → 自适应阈值 → 边缘检测 → 定位点检测
        → 透视变换校正 → ROI 提取 → 形态学去噪
        → 多特征融合判定（fill_score） → 置信度计算
    """

    # ---------- 阈值常量 ----------
    FILL_THRESHOLD = 0.20        # 填涂判定阈值（fill_score）
    UNCERTAIN_GAP = 0.08         # 最大值与次大值 fill_score 差距阈值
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
        self.question_options = {
            q["id"]: list(q.get("options", {}).keys())
            for q in self.questions
        }

        # 题目类型: {q_id: "single"|"multiple"}，默认全部 single
        raw_types = self.config.get("question_types", {})
        self.question_types = {}
        for q in self.questions:
            qid = q["id"]
            self.question_types[qid] = raw_types.get(str(qid), raw_types.get(qid, "single"))

        # 模板四个角的标准坐标（用于透视变换的目标点）
        cm = self.config.get("corner_markers", {})
        self.template_corners = np.array([
            [cm.get("top_left", [0, 0])[0], cm.get("top_left", [0, 0])[1]],
            [cm.get("top_right", [self.template_w, 0])[0], cm.get("top_right", [self.template_w, 0])[1]],
            [cm.get("bottom_left", [0, self.template_h])[0], cm.get("bottom_left", [0, self.template_h])[1]],
            [cm.get("bottom_right", [self.template_w, self.template_h])[0], cm.get("bottom_right", [self.template_w, self.template_h])[1]],
        ], dtype=np.float32)

        # 透视变换目标点（左上、右上、左下、右下）
        # 使用 w-1 / h-1 作为最大坐标（像素索引从 0 开始）
        self.dst_points = np.array([
            [0, 0],
            [self.template_w - 1, 0],
            [0, self.template_h - 1],
            [self.template_w - 1, self.template_h - 1],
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
        self.question_options = {
            q["id"]: list(q.get("options", {}).keys())
            for q in self.questions
        }

        raw_types = self.config.get("question_types", {})
        self.question_types = {}
        for q in self.questions:
            qid = q["id"]
            self.question_types[qid] = raw_types.get(str(qid), raw_types.get(qid, "single"))

        cm = self.config.get("corner_markers", {})
        self.template_corners = np.array([
            [cm.get("top_left", [0, 0])[0], cm.get("top_left", [0, 0])[1]],
            [cm.get("top_right", [self.template_w, 0])[0], cm.get("top_right", [self.template_w, 0])[1]],
            [cm.get("bottom_left", [0, self.template_h])[0], cm.get("bottom_left", [0, self.template_h])[1]],
            [cm.get("bottom_right", [self.template_w, self.template_h])[0], cm.get("bottom_right", [self.template_w, self.template_h])[1]],
        ], dtype=np.float32)

        self.dst_points = np.array([
            [0, 0],
            [self.template_w - 1, 0],
            [0, self.template_h - 1],
            [self.template_w - 1, self.template_h - 1],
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
            [self.template_w - 1, 0],
            [0, self.template_h - 1],
            [self.template_w - 1, self.template_h - 1],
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

        策略（按优先级）:
            1. 优先检测整张答题卡最大外框四边形（最可靠）
            2. 最大外框失败时，在四个角落区域搜寻定位标记
            3. 兜底使用图片四个角
        """
        h, w = binary.shape

        # 查找所有外部轮廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # --- 策略 1: 最大外框四边形（优先） ---
        contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)
        for cnt in contours_sorted:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) != 4:
                continue
            area = cv2.contourArea(approx)
            # 必须满足：面积至少占图片 50%
            if area < w * h * 0.5:
                continue
            # 外接矩形宽高至少占图片 60%
            rx, ry, rw, rh = cv2.boundingRect(approx)
            if rw < w * 0.6 or rh < h * 0.6:
                continue
            return approx.reshape(4, 2).astype(np.float32)

        # --- 策略 2: 四角定位标记 ---
        corner_size = min(w, h) // 5

        corner_regions = [
            (0, 0, corner_size, corner_size),                               # 左上
            (w - corner_size, 0, corner_size, corner_size),                 # 右上
            (0, h - corner_size, corner_size, corner_size),                 # 左下
            (w - corner_size, h - corner_size, corner_size, corner_size),   # 右下
        ]

        corner_points = []
        for rx, ry, rw_roi, rh_roi in corner_regions:
            region_contours = []
            for cnt in contours:
                M = cv2.moments(cnt)
                if M["m00"] <= 0:
                    continue
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                if rx <= cx <= rx + rw_roi and ry <= cy <= ry + rh_roi:
                    region_contours.append(cnt)

            if region_contours:
                best = max(region_contours, key=cv2.contourArea)
                M = cv2.moments(best)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    corner_points.append([cx, cy])

        if len(corner_points) >= 4:
            return np.array(corner_points[:4], dtype=np.float32)

        # --- 策略 3: 兜底使用图片四角 ---
        return np.array([
            [0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]
        ], dtype=np.float32)

    # ==================== 透视变换 ====================

    def _order_points(self, pts: np.ndarray) -> np.ndarray:
        """将四个点排序为 [左上, 右上, 左下, 右下]。

        排序依据:
            sum(x+y) 最小 → 左上
            sum(x+y) 最大 → 右下
            diff(y-x) 最小 → 右上
            diff(y-x) 最大 → 左下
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
            4. fill_score = 0.75 * center_density + 0.25 * connected_ratio

        fill_score 的设计意图:
            - 空心圆圈：边框在 ROI 边缘，中心区域空白 → center_density ≈ 0
            - 填涂圆圈：中心区域被填满 → center_density 高
            - 加权后 fill_score 能有效区分填涂与未填涂

        返回:
            dict: 包含各项特征值和二值化后的 ROI 图像
        """
        if roi.size == 0:
            return {
                "black_ratio": 0.0,
                "connected_ratio": 0.0,
                "center_density": 0.0,
                "fill_score": 0.0,
                "binary": None,
            }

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

        # 特征 3: 中心区域密度（排除边缘噪声/圆圈边框）
        #         取 ROI 中间 50% 区域：y 方向 25%~75%，x 方向 25%~75%
        h, w = roi.shape
        cy1 = int(h * 0.25)
        cy2 = int(h * 0.75)
        cx1 = int(w * 0.25)
        cx2 = int(w * 0.75)
        center = cleaned[cy1:cy2, cx1:cx2]
        center_total = center.size
        center_black = cv2.countNonZero(center) if center_total > 0 else 0
        center_density = center_black / center_total if center_total > 0 else 0.0

        # 特征 4: 综合填涂分数
        #         中心密度权重 75%（最能区分空心 vs 填涂）
        #         连通域权重 25%（辅助排除分散噪点）
        fill_score = 0.75 * center_density + 0.25 * connected_ratio

        return {
            "black_ratio": round(float(black_ratio), 4),
            "connected_ratio": round(float(connected_ratio), 4),
            "center_density": round(float(center_density), 4),
            "fill_score": round(float(fill_score), 4),
            "binary": cleaned,
        }

    # ==================== 答题判定 ====================

    def _determine_answer(self, ratios: dict, details: dict,
                          question_type: str = "single") -> dict:
        """根据四个选项的 fill_score 判定最终答案。

        单选规则 (question_type="single"):
            - 全部 fill_score < FILL_THRESHOLD  → UNANSWERED
            - 超过阈值的选项 ≥ 2 个            → MULTI（异常）
            - 仅 1 个达标，gap < UNCERTAIN_GAP → UNCERTAIN
            - 仅 1 个达标，gap ≥ UNCERTAIN_GAP → OK

        多选规则 (question_type="multiple"):
            - 全部 fill_score < FILL_THRESHOLD  → UNANSWERED
            - ≥ 1 个达标 → OK，answer = 达标选项拼接（如 "AC"）
            - 多选不做 UNCERTAIN 判定（避免误判）

        返回:
            dict: {answer, confidence, flag, filled_options, ratios}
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

        # ---- 多选模式 ----
        if question_type == "multiple":
            # 多个填涂是多选题的正常状态
            answer_str = "".join(
                sorted(opts[i] for i in range(len(opts)) if vals[i] >= self.FILL_THRESHOLD)
            )
            confidence = min(1.0, max_val / 0.60)
            return {
                "answer": answer_str,
                "confidence": round(float(confidence), 2),
                "flag": "OK",
                "filled_options": filled,
                "ratios": {o: round(float(v), 3) for o, v in ratios.items()},
            }

        # ---- 单选模式 ----
        # 情况 2: 多选（异常）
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

        如果输入图片尺寸与模板尺寸完全一致，跳过定位和透视校正，
        直接使用原图进行 ROI 分析（避免误检测内部元素导致错位）。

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
        img_h, img_w = img.shape[:2]

        if DEBUG_OMR:
            print(f"[DEBUG] 输入图片尺寸: {img_w} x {img_h}")
            print(f"[DEBUG] 模板尺寸: {self.template_w} x {self.template_h}")

        # 2. 预处理
        gray, equalized, binary = self._preprocess(img)

        # 3. 判断是否需要透视校正
        if img_w == self.template_w and img_h == self.template_h:
            # 尺寸完全一致，跳过定位和透视校正
            warped_gray = gray
            warped_color = img.copy()
            if DEBUG_OMR:
                print("[DEBUG] 图片尺寸与模板一致，跳过透视校正")
        else:
            # 尺寸不一致，进行定位和透视校正
            src_pts = self._detect_card_corners(binary)
            if DEBUG_OMR:
                print(f"[DEBUG] 透视校正源点: {src_pts.tolist()}")
            warped_gray = self._perspective_correct(gray, src_pts)
            warped_color = self._perspective_correct(img, src_pts)

        # 4. 逐题检测
        questions_result = {}
        for q_cfg in self.questions:
            q_id = q_cfg["id"]
            option_ratios = {}   # 存放 fill_score
            option_details = {}  # 存放完整 fill_info

            for opt_name, roi in q_cfg["options"].items():
                x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]

                # 边界保护
                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(x + w, self.template_w)
                y2 = min(y + h, self.template_h)

                if x2 <= x1 or y2 <= y1:
                    # ROI 完全超出边界，fill_score = 0
                    fill_info = {
                        "black_ratio": 0.0,
                        "connected_ratio": 0.0,
                        "center_density": 0.0,
                        "fill_score": 0.0,
                        "binary": None,
                    }
                else:
                    roi_gray = warped_gray[y1:y2, x1:x2]
                    fill_info = self._analyze_fill(roi_gray)

                # 使用 fill_score 作为判定主指标
                option_ratios[opt_name] = fill_info["fill_score"]
                option_details[opt_name] = fill_info

            q_type = self.question_types.get(q_id, "single")
            answer_info = self._determine_answer(option_ratios, option_details, q_type)
            questions_result[q_id] = answer_info

            if DEBUG_OMR:
                scores_str = "  ".join(
                    f"{o}={option_ratios[o]:.2f}" for o in sorted(option_ratios.keys())
                )
                print(f"  Q{q_id} {scores_str} -> {answer_info['answer']} {answer_info['flag']}")

        # 5. 生成标注图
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

        支持单选和多选题:
            - 单选: 学生 answer 与标准 answer 字符串完全相等
            - 多选: 将 answer 字符串拆为集合，比较集合相等（忽略顺序）

        参数:
            student_answers: detect_answers() 返回的 questions 字典
            standard_answers: {题号: 正确选项}，如 {1: "A", 2: "AC", ...}

        返回:
            dict: score, correct, total, wrong_questions, review_questions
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
            student_ans = info.get("answer", "?")
            flag = info.get("flag", "ERROR")
            q_type = self.question_types.get(q_id, "single")
            valid_opts = set(self.question_options.get(q_id, []))
            std_set = set(str(std_ans))
            effective_multiple = q_type == "multiple" or len(std_set) > 1

            if valid_opts and not std_set.issubset(valid_opts):
                wrong_qs.append(q_id)
                review_qs.append(q_id)
                continue

            if effective_multiple:
                # 多选: 比较集合。若模板题型误设为 single，detect_answers
                # 会把多涂标为 MULTI，此时仍可用 filled_options 判分。
                filled_options = info.get("filled_options", [])
                if filled_options:
                    stu_set = set(str(o) for o in filled_options)
                elif flag == "OK":
                    stu_set = set(str(student_ans))
                else:
                    stu_set = set()
                if stu_set == std_set and flag in ("OK", "MULTI"):
                    correct += 1
                else:
                    wrong_qs.append(q_id)
            else:
                # 单选: 字符串比较
                if student_ans == std_ans and flag == "OK":
                    correct += 1
                else:
                    wrong_qs.append(q_id)

            if flag in ("UNCERTAIN", "UNANSWERED") or (flag == "MULTI" and not effective_multiple):
                review_qs.append(q_id)

        score = round(correct / total * 100) if total > 0 else 0

        return {
            "score": score,
            "correct": correct,
            "total": total,
            "wrong_questions": sorted(wrong_qs),
            "review_questions": sorted(review_qs),
        }
