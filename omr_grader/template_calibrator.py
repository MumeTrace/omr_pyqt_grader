# 文件路径: omr_pyqt_grader/omr_grader/template_calibrator.py
# 功能: 半自动模板标定器 — 从空白答题卡图片检测选项 ROI 并生成配置

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np


class TemplateCalibrator:
    """半自动模板标定器。

    检测策略:
        1. HoughCircles（严格→宽松，param2=25/20/15）
        2. 轮廓 RETR_LIST 兜底（极宽松过滤）
        3. 合并去重 + 面积中位数截断

    分组策略（规则网格拟合，专为单列纵向）:
        1. 1D K-Means 对 x 聚类 → 4 条列中心
        2. 按 x 容差过滤非选项列噪声
        3. 从列内间距估算 row_step
        4. 打分搜索最佳 y_start
        5. 网格点最近匹配 → 80 个 ROI
    """

    ROI_PADDING_RATIO = 0.35
    MERGE_DIST_RATIO = 0.5

    # ==================== 图像加载 ====================

    @staticmethod
    def load_image(image_path: str) -> np.ndarray:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片文件不存在: {image_path}")
        with open(image_path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"无法解码图片: {image_path}")
        return img

    # ==================== 1D K-Means ====================

    @staticmethod
    def _kmeans_1d(values: np.ndarray, k: int, max_iter: int = 30) -> np.ndarray:
        n = len(values)
        if n < k:
            return np.array(sorted(values))
        if k <= 1:
            return np.array([np.mean(values)])
        sorted_vals = np.sort(values)
        centers = np.array([
            float(np.percentile(sorted_vals, (i + 1) * 100.0 / (k + 1)))
            for i in range(k)
        ])
        for _ in range(max_iter):
            dists = np.abs(values[:, None] - centers[None, :])
            labels = np.argmin(dists, axis=1)
            new_centers = np.zeros(k)
            for i in range(k):
                mask = labels == i
                if np.any(mask):
                    new_centers[i] = float(np.mean(values[mask]))
                else:
                    return centers  # empty cluster
            if np.allclose(centers, new_centers, atol=0.5):
                centers = new_centers
                break
            centers = new_centers
        return np.sort(centers)

    # ==================== HoughCircles ====================

    def _detect_circles_hough(
        self, gray: np.ndarray, img_w: int, img_h: int,
        target_count: int = 80,
    ) -> List[dict]:
        min_dim = min(img_w, img_h)
        min_radius = max(8, int(min_dim * 0.006))
        max_radius = max(15, int(min_dim * 0.025))
        min_dist = max(20, int(min_dim * 0.025))
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)

        param2_values = [25, 20, 15]
        chosen_circles = None
        for p2 in param2_values:
            circles = cv2.HoughCircles(
                blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_dist,
                param1=50, param2=p2, minRadius=min_radius, maxRadius=max_radius,
            )
            if circles is not None and len(circles[0]) >= target_count * 0.6:
                chosen_circles = circles
                break
            if circles is not None:
                chosen_circles = circles

        if chosen_circles is None:
            return []

        circles_arr = np.round(chosen_circles[0]).astype(int)
        all_radii = [c[2] for c in circles_arr]
        median_r = float(np.median(all_radii)) if all_radii else 15.0
        padding = max(4, int(median_r * self.ROI_PADDING_RATIO))

        candidates = []
        for cx, cy, r in circles_arr:
            if cx < r or cy < r or cx > img_w - r or cy > img_h - r:
                continue
            if r < median_r * 0.5 or r > median_r * 1.5:
                continue
            area = np.pi * r * r
            candidates.append({
                "x": max(0, cx - r - padding), "y": max(0, cy - r - padding),
                "w": 2 * (r + padding), "h": 2 * (r + padding),
                "cx": float(cx), "cy": float(cy), "r": float(r),
                "area": float(area), "circularity": 1.0, "source": "hough",
            })
        return candidates

    # ==================== 轮廓兜底 ====================

    def _detect_candidates_contour(
        self, gray: np.ndarray, img_w: int, img_h: int,
    ) -> Tuple[List[dict], dict]:
        min_dim = min(img_w, img_h)
        min_box = max(10, int(min_dim * 0.008))
        max_box = max(25, int(min_dim * 0.06))
        stats = {"too_small": 0, "too_large": 0, "bad_aspect": 0,
                 "near_edge": 0, "accepted": 0}

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        edge_margin = max(3, int(min_dim * 0.005))
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < min_box * 0.4 or bh < min_box * 0.4:
                stats["too_small"] += 1; continue
            if bw > max_box * 3.0 or bh > max_box * 3.0:
                stats["too_large"] += 1; continue
            ratio = bw / bh if bh > 0 else 0
            if ratio < 0.25 or ratio > 4.0:
                stats["bad_aspect"] += 1; continue
            if (bx < edge_margin or by < edge_margin or
                    bx + bw > img_w - edge_margin or by + bh > img_h - edge_margin):
                stats["near_edge"] += 1; continue
            area = float(cv2.contourArea(cnt))
            peri = float(cv2.arcLength(cnt, True))
            circ = (4.0 * np.pi * area / (peri * peri)) if peri > 0 else 0.0
            if circ < 0.05:
                continue
            stats["accepted"] += 1
            candidates.append({
                "x": int(bx), "y": int(by), "w": int(bw), "h": int(bh),
                "cx": float(bx + bw / 2.0), "cy": float(by + bh / 2.0),
                "r": float(min(bw, bh) / 2.0), "area": area,
                "circularity": round(float(circ), 4), "source": "contour",
            })
        return candidates, stats

    # ==================== 合并重叠 ====================

    def _merge_overlapping(self, candidates: List[dict]) -> List[dict]:
        if len(candidates) <= 1:
            return candidates
        n = len(candidates)
        kept = [True] * n
        for i in range(n):
            if not kept[i]:
                continue
            ci = candidates[i]
            cxi, cyi = ci["cx"], ci["cy"]
            max_dim_i = max(ci["w"], ci["h"])
            for j in range(i + 1, n):
                if not kept[j]:
                    continue
                cj = candidates[j]
                threshold = max(max_dim_i, max(cj["w"], cj["h"])) * self.MERGE_DIST_RATIO
                dist = np.sqrt((cxi - cj["cx"]) ** 2 + (cyi - cj["cy"]) ** 2)
                if dist < threshold:
                    if ci["area"] >= cj["area"]:
                        kept[j] = False
                    else:
                        kept[i] = False
                        break
        return [candidates[i] for i in range(n) if kept[i]]

    # ==================== 规则网格拟合（核心） ====================

    def _fit_regular_grid_single_column(
        self, candidates: List[dict],
        question_count: int, option_labels: List[str],
        img_w: int, img_h: int,
    ) -> Tuple[Optional[List[List[dict]]], dict]:
        """规则网格拟合：x 聚类 → 过滤 → 估算 row_step → 搜索 y_start → 网格匹配。

        与 y K-Means 不同，此方法假设题目行等间距排列，通过打分搜索
        寻找最优 y_start，天然免疫干扰点。

        返回: (grid_20x4, debug_info)，失败时 grid=None。
        """
        n_cols = len(option_labels)
        n_rows = question_count
        expected_total = n_rows * n_cols
        debug = {}

        if len(candidates) < expected_total:
            debug["error"] = f"候选数不足: {len(candidates)} < {expected_total}"
            return None, debug

        # ---- Step 1: x 聚类为列 ----
        xs = np.array([c["cx"] for c in candidates], dtype=np.float64)
        col_centers = self._kmeans_1d(xs, n_cols)
        debug["col_centers"] = [round(float(c), 1) for c in col_centers]
        col_labels = np.argmin(np.abs(xs[:, None] - col_centers[None, :]), axis=1)
        debug["col_counts"] = [int(np.sum(col_labels == i)) for i in range(n_cols)]

        # ---- Step 2: x 容差过滤 ----
        avg_w = float(np.mean([c["w"] for c in candidates])) if candidates else 40.0
        avg_h = float(np.mean([c["h"] for c in candidates])) if candidates else 40.0
        x_tolerance = max(avg_w * 1.2, img_w * 0.025)
        filtered = [c for c in candidates
                    if float(np.min(np.abs(col_centers - c["cx"]))) <= x_tolerance]
        debug["filtered_count"] = len(filtered)

        # ---- Step 2b: y 间隙去离群 ----
        if len(filtered) > expected_total:
            all_y = np.array([c["cy"] for c in filtered])
            sorted_y = np.sort(all_y)
            gaps = np.diff(sorted_y)
            if len(gaps) > 0:
                max_gap_idx = int(np.argmax(gaps))
                split_y = sorted_y[max_gap_idx] + gaps[max_gap_idx] / 2.0
                lower = [c for c in filtered if c["cy"] < split_y]
                upper = [c for c in filtered if c["cy"] >= split_y]
                if len(upper) >= expected_total:
                    filtered = upper
                elif len(lower) >= expected_total:
                    filtered = lower
            debug["filtered_count"] = len(filtered)

        if len(filtered) < expected_total:
            debug["error"] = f"过滤后候选不足: {len(filtered)} < {expected_total}"
            return None, debug

        # ---- Step 3: 从列内间距估算 row_step ----
        min_step = img_h * 0.010
        max_step = img_h * 0.085
        all_steps = []
        for ci in range(n_cols):
            col_cands = sorted(
                [c for c in filtered
                 if np.argmin(np.abs(col_centers - c["cx"])) == ci],
                key=lambda c: c["cy"]
            )
            for k in range(len(col_cands) - 1):
                gap = col_cands[k + 1]["cy"] - col_cands[k]["cy"]
                if min_step <= gap <= max_step:
                    all_steps.append(gap)

        if all_steps:
            row_step = float(np.median(all_steps))
        else:
            # 兜底：y 范围 / (n_rows - 1)
            ys_f = [c["cy"] for c in filtered]
            row_step = (max(ys_f) - min(ys_f)) / max(n_rows - 1, 1)
        debug["estimated_row_step"] = round(row_step, 2)

        # ---- Step 4: 搜索最佳 y_start ----
        # 候选 y_start：取第一列候选的 cy（限制在 img_h*0.4 以内）
        ys_all = sorted(set(round(c["cy"], 1) for c in filtered
                           if c["cy"] < img_h * 0.4))
        if not ys_all:
            ys_all = sorted(set(round(c["cy"], 1) for c in filtered))

        # row_step 微调候选
        step_candidates = [row_step * s for s in [0.96, 0.98, 1.0, 1.02, 1.04]]
        match_tol = max(avg_w, avg_h) * 1.8

        best_score = -1
        best_grid = None
        best_rc = None
        best_step = row_step
        best_y0 = 0.0

        for y_start in ys_all:
            for step in step_candidates:
                row_centers = np.array(
                    [y_start + i * step for i in range(n_rows)],
                    dtype=np.float64
                )
                used = [False] * len(filtered)
                matched = 0
                total_dist = 0.0
                grid = [[None for _ in range(n_cols)] for _ in range(n_rows)]
                ok = True

                for ri in range(n_rows):
                    for ci in range(n_cols):
                        gx, gy = col_centers[ci], row_centers[ri]
                        best_idx = -1
                        best_d = float("inf")
                        for idx, c in enumerate(filtered):
                            if used[idx]:
                                continue
                            d = np.sqrt((c["cx"] - gx) ** 2 + (c["cy"] - gy) ** 2)
                            if d < best_d:
                                best_d = d
                                best_idx = idx
                        if best_idx >= 0 and best_d <= match_tol:
                            grid[ri][ci] = filtered[best_idx]
                            used[best_idx] = True
                            matched += 1
                            total_dist += best_d
                        else:
                            ok = False

                score = matched * 1000 - total_dist
                if score > best_score:
                    best_score = score
                    best_grid = grid
                    best_rc = row_centers
                    best_step = step
                    best_y0 = y_start

        debug["best_y_start"] = round(best_y0, 2)
        debug["best_row_step"] = round(best_step, 2)
        debug["best_matched"] = best_score > 0 and best_grid is not None

        if best_grid is None:
            debug["error"] = "网格匹配失败：未找到有效 y_start"
            return None, debug

        # ---- 检查完整性 ----
        missing = []
        for ri in range(n_rows):
            for ci in range(n_cols):
                if best_grid[ri][ci] is None:
                    missing.append((ri + 1, option_labels[ci]))

        if missing:
            debug["error"] = (
                f"网格匹配后 {len(missing)} 个点缺失: "
                + ", ".join(f"Q{q}{o}" for q, o in missing[:12])
                + ("..." if len(missing) > 12 else "")
            )
            return None, debug

        # 补充行候选数诊断
        row_counts = []
        for ri in range(n_rows):
            row_cands = [c for c in filtered
                         if abs(c["cy"] - best_rc[ri]) < match_tol * 0.5]
            row_counts.append(len(row_cands))
        debug["row_counts"] = row_counts

        return best_grid, debug

    # ==================== 方框检测 ====================

    def _detect_candidates_square(
        self, gray: np.ndarray, img_w: int, img_h: int,
    ) -> Tuple[List[dict], dict]:
        """检测空心方框选项。使用轮廓检测 + 宽高比/面积过滤。

        跳过 HoughCircles，直接使用 RETR_LIST 轮廓检测。
        方框的 extent 和 circularity 特征与圆圈不同，需要专门适配。
        """
        min_dim = min(img_w, img_h)
        min_box = max(10, int(min_dim * 0.008))
        max_box = max(35, int(min_dim * 0.05))

        stats = {"too_small": 0, "too_large": 0, "bad_aspect": 0,
                 "low_extent": 0, "near_edge": 0, "accepted": 0}

        # 自适应阈值二值化（对方框边框更敏感）
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # 形态学闭运算连接断裂边框
        kernel = np.ones((3, 3), np.uint8)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []
        edge_margin = max(3, int(min_dim * 0.005))

        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)

            if bw < min_box * 0.5 or bh < min_box * 0.5:
                stats["too_small"] += 1; continue
            if bw > max_box * 2.5 or bh > max_box * 2.5:
                stats["too_large"] += 1; continue

            # 方框宽高比：允许 0.55~1.45（比圆圈稍宽松）
            ratio = bw / bh if bh > 0 else 0
            if ratio < 0.55 or ratio > 1.45:
                stats["bad_aspect"] += 1; continue

            # 太靠边缘
            if (bx < edge_margin or by < edge_margin or
                    bx + bw > img_w - edge_margin or
                    by + bh > img_h - edge_margin):
                stats["near_edge"] += 1; continue

            area = float(cv2.contourArea(cnt))
            box_area = float(bw * bh)
            extent = area / box_area if box_area > 0 else 0.0

            # 方框是空心矩形，extent 通常 0.15~0.8
            if extent < 0.10 or extent > 1.2:
                stats["low_extent"] += 1; continue

            stats["accepted"] += 1
            candidates.append({
                "x": int(bx), "y": int(by), "w": int(bw), "h": int(bh),
                "cx": float(bx + bw / 2.0), "cy": float(by + bh / 2.0),
                "r": float(min(bw, bh) / 2.0), "area": area,
                "circularity": 0.0, "source": "square",
            })

        return candidates, stats

    # ==================== 生成配置 ====================

    def generate_config(
        self, image_path: str, question_count: int,
        valid_options: List[str], layout_mode: str = "单列纵向",
        option_shape: str = "circle",
    ) -> Tuple[Optional[dict], Optional[np.ndarray], str]:
        """从模板图片生成 template_config.json 兼容的配置字典。

        参数:
            image_path:      空白模板图片路径
            question_count:  题目数量
            valid_options:   选项标签列表
            layout_mode:     布局模式
            option_shape:    "circle"（圆圈）或 "square"（方框）
        """
        try:
            img = self.load_image(image_path)
        except Exception as e:
            return None, None, f"无法加载模板图片: {str(e)}"

        img_h, img_w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        expected_total = question_count * len(valid_options)

        n_hough = 0
        hough_cands = []
        contour_cands = []
        contour_stats = {}

        if option_shape == "square":
            # 方框模式：跳过 Hough，直接使用轮廓检测
            contour_cands, contour_stats = self._detect_candidates_square(
                gray, img_w, img_h
            )
            n_contour = len(contour_cands)
            all_cands = contour_cands
            detection_label = "方框轮廓检测"
        else:
            # 圆圈模式（默认）：HoughCircles 优先，轮廓兜底
            hough_cands = self._detect_circles_hough(
                gray, img_w, img_h, expected_total
            )
            n_hough = len(hough_cands)
            if n_hough < expected_total * 0.8:
                contour_cands, contour_stats = self._detect_candidates_contour(
                    gray, img_w, img_h
                )
            n_contour = len(contour_cands)
            all_cands = hough_cands + contour_cands
            detection_label = "Hough + 轮廓兜底"

        if not all_cands:
            return None, None, (
                f"未检测到任何候选选项框。\n\n"
                f"图片: {img_w}×{img_h}\n"
                f"选项形状: {option_shape}\n"
                f"检测方式: {detection_label}\n"
                f"Hough: {n_hough} | 轮廓: {n_contour}"
            )

        merged = self._merge_overlapping(all_cands)
        n_merged = len(merged)
        max_keep = int(expected_total * 2.0)
        if n_merged > max_keep:
            areas = [c["area"] for c in merged]
            med_area = float(np.median(areas)) if areas else 1000.0
            merged.sort(key=lambda c: abs(c["area"] - med_area))
            merged = merged[:max_keep]
            n_merged = len(merged)

        if n_merged < expected_total:
            diag = [
                f"检测到的选项框数量不足。",
                f"选项形状: {option_shape}",
                f"期望: {expected_total} 个（{question_count}题×{len(valid_options)}选项）",
                f"图片: {img_w}×{img_h}",
            ]
            if option_shape == "square":
                diag.append(f"方框检测: {n_contour} | 合并: {n_merged}")
            else:
                diag.append(f"Hough: {n_hough} | Contour: {n_contour} | 合并: {n_merged}")
            if contour_stats:
                diag += [f"轮廓过滤: {contour_stats}"]
            return None, None, "\n".join(diag)

        # 规则网格拟合（方框和圆圈共用）
        grid, debug = self._fit_regular_grid_single_column(
            merged, question_count, valid_options, img_w, img_h,
        )

        if grid is None:
            diag = [
                f"行列聚类失败。",
                f"选项形状: {option_shape}",
                f"候选: 合并={n_merged}",
                f"图片: {img_w}×{img_h}",
            ]
            if option_shape != "square":
                diag[2] = f"候选: Hough={n_hough} Contour={n_contour} 合并={n_merged}"
            if "col_centers" in debug:
                diag.append(f"列中心: {debug['col_centers']}")
                diag.append(f"各列候选数: {debug['col_counts']}")
            if "filtered_count" in debug:
                diag.append(f"过滤后: {debug['filtered_count']} 个")
            if "estimated_row_step" in debug:
                diag.append(f"估算 row_step: {debug['estimated_row_step']}")
            if "best_y_start" in debug:
                diag.append(f"最佳 y_start: {debug['best_y_start']}")
            if "best_row_step" in debug:
                diag.append(f"最佳 row_step: {debug['best_row_step']}")
            if "error" in debug:
                diag.append(f"\n{debug['error']}")
            return None, None, "\n".join(diag)

        # 构建 questions — 圆圈用 r+padding，方框用 w/h+padding
        is_square = (option_shape == "square")
        if is_square:
            padding = max(4, int(min(
                np.mean([c["w"] for row in grid for c in row]),
                np.mean([c["h"] for row in grid for c in row])
            ) * 0.20))
        else:
            all_radii = [c.get("r", max(c["w"], c["h"]) / 2.0)
                        for row in grid for c in row]
            median_r = float(np.median(all_radii)) if all_radii else 20.0
            padding = max(4, int(median_r * self.ROI_PADDING_RATIO))

        questions = []
        for row_idx, row_cands in enumerate(grid):
            q_id = row_idx + 1
            options = {}
            for col_idx, cand in enumerate(row_cands):
                opt_label = valid_options[col_idx]
                if is_square:
                    pad = padding
                    x = max(0, cand["x"] - pad)
                    y = max(0, cand["y"] - pad)
                    w_roi = min(cand["w"] + 2 * pad, img_w - x)
                    h_roi = min(cand["h"] + 2 * pad, img_h - y)
                    options[opt_label] = {"x": x, "y": y, "w": w_roi, "h": h_roi}
                else:
                    r = cand.get("r", max(cand["w"], cand["h"]) / 2.0)
                    cx, cy = cand["cx"], cand["cy"]
                    half = int(r + padding)
                    options[opt_label] = {
                        "x": max(0, int(cx - half)),
                        "y": max(0, int(cy - half)),
                        "w": min(half * 2, img_w - max(0, int(cx - half))),
                        "h": min(half * 2, img_h - max(0, int(cy - half))),
                    }
            questions.append({"id": q_id, "options": options})

        config = {
            "template": {"width": img_w, "height": img_h},
            "option_shape": option_shape,
            "option_labels": [str(o) for o in valid_options],
            "question_count": question_count,
            "questions": questions,
            "corner_markers": {
                "top_left": [0, 0], "top_right": [img_w, 0],
                "bottom_left": [0, img_h], "bottom_right": [img_w, img_h],
            },
        }

        return config, self.draw_preview(img, config), ""

    # ==================== 预览绘制 ====================

    def draw_preview(self, image: np.ndarray, config: dict) -> np.ndarray:
        preview = image.copy()
        for q_cfg in config.get("questions", []):
            q_id = q_cfg["id"]
            for opt_label, roi in q_cfg["options"].items():
                x, y, w_box, h_box = roi["x"], roi["y"], roi["w"], roi["h"]
                cv2.rectangle(preview, (x, y), (x + w_box, y + h_box),
                              (0, 0, 255), 2)
                label = f"{q_id}{opt_label}"
                tx, ty = x + w_box + 2, y + h_box // 2 + 5
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
                cv2.rectangle(preview, (tx - 1, ty - th - 2),
                              (tx + tw + 2, ty + 2), (0, 0, 255), -1)
                cv2.putText(preview, label, (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        return preview
