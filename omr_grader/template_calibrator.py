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

    # ==================== 单块网格拟合（内部复用） ====================

    @staticmethod
    def _cluster_candidates_1d(
        candidates: List[dict], axis: str, tolerance: float
    ) -> List[dict]:
        """按 x/y 坐标把候选点聚成窄带。"""
        key = "cx" if axis == "x" else "cy"
        if not candidates:
            return []

        groups = []
        for cand in sorted(candidates, key=lambda c: c[key]):
            value = float(cand[key])
            if not groups or abs(value - groups[-1]["center"]) > tolerance:
                groups.append({"center": value, "items": [cand]})
            else:
                groups[-1]["items"].append(cand)
                groups[-1]["center"] = float(
                    np.median([c[key] for c in groups[-1]["items"]])
                )

        for group in groups:
            group["count"] = len(group["items"])
        return groups

    @staticmethod
    def _question_counts_by_block(question_count: int, block_count: int) -> List[int]:
        base = question_count // block_count
        remainder = question_count % block_count
        return [base + (1 if i < remainder else 0) for i in range(block_count)]

    def _find_option_column_runs(
        self,
        candidates: List[dict],
        question_count: int,
        option_labels: List[str],
        img_w: int,
        block_count: int,
    ) -> Tuple[Optional[List[dict]], dict]:
        """从所有 x 窄带中选择最像选项列的连续列组。

        题号里的 0、标题里的圆形字母也可能被 Hough 识别出来。这里不直接
        kmeans 到 block_count，而是先找“连续 n 个、间距稳定、每列数量够”的
        列组，再组合成 1/2/3/... 个题块。
        """
        n_cols = len(option_labels)
        block_q_counts = self._question_counts_by_block(question_count, block_count)
        avg_w = float(np.mean([c["w"] for c in candidates])) if candidates else 40.0
        x_group_tol = max(avg_w * 0.75, img_w * 0.008)
        x_groups = self._cluster_candidates_1d(candidates, "x", x_group_tol)
        debug = {
            "x_group_count": len(x_groups),
            "x_group_centers": [round(float(g["center"]), 1) for g in x_groups],
            "x_group_counts": [int(g["count"]) for g in x_groups],
        }

        if len(x_groups) < n_cols * block_count:
            debug["error"] = "x 方向候选列不足"
            return None, debug

        runs_by_block = []
        for bi, rows in enumerate(block_q_counts):
            min_count = max(2, int(np.ceil(rows * 0.55)))
            runs = []
            for start in range(0, len(x_groups) - n_cols + 1):
                run = x_groups[start:start + n_cols]
                centers = np.array([g["center"] for g in run], dtype=np.float64)
                gaps = np.diff(centers)
                if len(gaps) == 0:
                    continue
                median_gap = float(np.median(gaps))
                if median_gap < avg_w * 0.9:
                    continue
                counts = [int(g["count"]) for g in run]
                enough = sum(1 for c in counts if c >= min_count)
                if enough < n_cols:
                    continue
                gap_std = float(np.std(gaps))
                count_score = sum(min(c, rows) for c in counts)
                extra_penalty = sum(max(0, c - rows) for c in counts) * 8.0
                score = count_score * 100.0 - gap_std * 120.0 - extra_penalty
                runs.append({
                    "block_index": bi,
                    "start": start,
                    "end": start + n_cols - 1,
                    "groups": run,
                    "centers": centers,
                    "score": score,
                    "gap_std": gap_std,
                    "counts": counts,
                })
            runs.sort(key=lambda r: r["score"], reverse=True)
            runs_by_block.append(runs[:12])

        if any(not runs for runs in runs_by_block):
            debug["error"] = "没有找到足够稳定的选项列组"
            return None, debug

        best_combo = None
        best_score = -float("inf")

        def search(depth: int, chosen: List[dict]):
            nonlocal best_combo, best_score
            if depth == block_count:
                ordered = sorted(chosen, key=lambda r: float(r["centers"][0]))
                used = set()
                for r in ordered:
                    idxs = set(range(r["start"], r["end"] + 1))
                    if used & idxs:
                        return
                    used |= idxs
                score = sum(r["score"] for r in ordered)
                for left, right in zip(ordered, ordered[1:]):
                    gap = float(right["centers"][0] - left["centers"][-1])
                    score += min(gap, img_w * 0.2) * 0.2
                if score > best_score:
                    best_score = score
                    best_combo = ordered
                return

            for run in runs_by_block[depth]:
                search(depth + 1, chosen + [run])

        search(0, [])
        if best_combo is None:
            debug["error"] = "选项列组互相重叠，无法组成布局"
            return None, debug

        debug["chosen_column_runs"] = [
            {
                "centers": [round(float(v), 1) for v in r["centers"]],
                "counts": r["counts"],
                "score": round(float(r["score"]), 1),
            }
            for r in best_combo
        ]
        return best_combo, debug

    def _build_questions_from_rows(
        self,
        rows: List[dict],
        option_labels: List[str],
        img_w: int,
        img_h: int,
        start_qid: int,
    ) -> List[dict]:
        questions = []
        for ri, row in enumerate(rows):
            q_id = start_qid + ri
            opts = {}
            for ci, cand in enumerate(row["cells"]):
                opt_label = option_labels[ci]
                r = cand.get("r", max(cand["w"], cand["h"]) / 2.0)
                cx, cy = cand["cx"], cand["cy"]
                half = int(r + max(4, int(r * self.ROI_PADDING_RATIO)))
                x = max(0, int(cx - half))
                y = max(0, int(cy - half))
                opts[opt_label] = {
                    "x": x,
                    "y": y,
                    "w": min(half * 2, img_w - x),
                    "h": min(half * 2, img_h - y),
                }
            questions.append({"id": q_id, "options": opts})
        return questions

    def _fit_block_with_columns(
        self,
        candidates: List[dict],
        col_centers: np.ndarray,
        question_count: int,
        option_labels: List[str],
        img_w: int,
        img_h: int,
        start_qid: int = 1,
    ) -> Tuple[Optional[List[dict]], float, int, int]:
        n_cols = len(option_labels)
        expected_total = question_count * n_cols
        if len(candidates) < expected_total:
            return None, float("inf"), 0, expected_total

        avg_w = float(np.mean([c["w"] for c in candidates])) if candidates else 40.0
        avg_h = float(np.mean([c["h"] for c in candidates])) if candidates else 40.0
        x_tol = max(avg_w * 1.15, img_w * 0.012)
        y_tol = max(avg_h * 0.85, img_h * 0.006)

        filtered = [
            c for c in candidates
            if float(np.min(np.abs(col_centers - c["cx"]))) <= x_tol
        ]
        if len(filtered) < expected_total:
            return None, float("inf"), len(filtered), expected_total

        y_groups = self._cluster_candidates_1d(filtered, "y", y_tol)
        row_candidates = []
        for group in y_groups:
            cells = []
            row_error = 0.0
            for cx in col_centers:
                best = None
                best_dx = float("inf")
                for cand in group["items"]:
                    dx = abs(float(cand["cx"]) - float(cx))
                    if dx < best_dx:
                        best = cand
                        best_dx = dx
                if best is None or best_dx > x_tol:
                    cells = []
                    break
                cells.append(best)
                row_error += best_dx
            if len(cells) == n_cols:
                row_candidates.append({
                    "cy": float(np.median([c["cy"] for c in cells])),
                    "cells": cells,
                    "error": row_error,
                })

        row_candidates.sort(key=lambda r: r["cy"])
        best_rows = None
        best_error = float("inf")

        if len(row_candidates) >= question_count:
            for start in range(0, len(row_candidates) - question_count + 1):
                rows = row_candidates[start:start + question_count]
                ys = np.array([r["cy"] for r in rows], dtype=np.float64)
                gaps = np.diff(ys)
                if len(gaps):
                    median_gap = float(np.median(gaps))
                    if median_gap < avg_h * 1.2:
                        continue
                    regularity = float(np.std(gaps))
                else:
                    regularity = 0.0
                total_error = sum(r["error"] for r in rows) + regularity * 10.0
                if total_error < best_error:
                    best_error = total_error
                    best_rows = rows

        if best_rows is None:
            return None, float("inf"), len(row_candidates) * n_cols, expected_total

        questions = self._build_questions_from_rows(
            best_rows, option_labels, img_w, img_h, start_qid
        )
        return questions, best_error, expected_total, expected_total

    def _rows_for_column_run(
        self,
        candidates: List[dict],
        col_centers: np.ndarray,
        img_w: int,
        img_h: int,
        min_options: int = 4,
    ) -> Tuple[List[dict], float]:
        """按一组选项列中心提取题目行，允许每行选项数量不同。"""
        if not candidates or len(col_centers) < min_options:
            return [], float("inf")

        avg_w = float(np.mean([c["w"] for c in candidates]))
        avg_h = float(np.mean([c["h"] for c in candidates]))
        x_tol = max(avg_w * 1.15, img_w * 0.012)
        y_tol = max(avg_h * 0.85, img_h * 0.006)

        filtered = [
            c for c in candidates
            if float(np.min(np.abs(col_centers - c["cx"]))) <= x_tol
        ]
        if not filtered:
            return [], float("inf")

        y_groups = self._cluster_candidates_1d(filtered, "y", y_tol)
        rows = []
        for group in y_groups:
            cells = []
            row_error = 0.0
            for cx in col_centers:
                best = None
                best_dx = float("inf")
                for cand in group["items"]:
                    dx = abs(float(cand["cx"]) - float(cx))
                    if dx < best_dx:
                        best = cand
                        best_dx = dx
                if best is None or best_dx > x_tol:
                    break
                cells.append(best)
                row_error += best_dx

            if len(cells) >= min_options:
                cy = float(np.median([c["cy"] for c in cells]))
                rows.append({"cy": cy, "cells": cells, "error": row_error})

        rows.sort(key=lambda r: r["cy"])
        if len(rows) >= 2:
            gaps = np.diff(np.array([r["cy"] for r in rows], dtype=np.float64))
            regularity = float(np.std(gaps))
        else:
            regularity = 0.0
        total_error = sum(r["error"] for r in rows) + regularity * 10.0
        return rows, total_error

    def _fit_flexible_layout(
        self,
        candidates: List[dict],
        question_count: int,
        option_labels: List[str],
        img_w: int,
        img_h: int,
        block_count: int,
    ) -> Tuple[Optional[List[dict]], float, int, int]:
        """自动拟合多题块布局，支持每题不同选项数量。

        题块按 x 方向排列；每个题块内按 y 从上到下编号。每一行检测到
        多少个连续选项圈，就给这一题生成多少个选项 ROI。
        """
        if question_count <= 0 or len(option_labels) < 2:
            return None, float("inf"), 0, question_count

        avg_w = float(np.mean([c["w"] for c in candidates])) if candidates else 40.0
        x_group_tol = max(avg_w * 0.75, img_w * 0.008)
        x_groups = self._cluster_candidates_1d(candidates, "x", x_group_tol)
        max_cols = min(len(option_labels), max(2, len(x_groups)))
        min_row_options = min(4, len(option_labels))
        run_candidates = []

        for col_count in range(min_row_options, max_cols + 1):
            for start in range(0, len(x_groups) - col_count + 1):
                run = x_groups[start:start + col_count]
                centers = np.array([g["center"] for g in run], dtype=np.float64)
                gaps = np.diff(centers)
                if len(gaps) and float(np.median(gaps)) < avg_w * 0.9:
                    continue
                gap_std = float(np.std(gaps)) if len(gaps) else 0.0
                rows, err = self._rows_for_column_run(
                    candidates, centers, img_w, img_h,
                    min_options=min_row_options,
                )
                if not rows:
                    continue
                cell_count = sum(len(r["cells"]) for r in rows)
                avg_cells = cell_count / max(len(rows), 1)
                fullish_rows = sum(1 for r in rows if len(r["cells"]) >= min(4, col_count))
                score = (
                    len(rows) * 10000.0
                    + cell_count * 180.0
                    + avg_cells * 500.0
                    + fullish_rows * 300.0
                    - err
                    - gap_std * 150.0
                )
                run_candidates.append({
                    "start": start,
                    "end": start + col_count - 1,
                    "centers": centers,
                    "rows": rows,
                    "error": err + gap_std * 10.0,
                    "score": score,
                    "cell_count": cell_count,
                })

        if not run_candidates:
            return None, float("inf"), 0, question_count

        run_candidates.sort(key=lambda r: r["score"], reverse=True)
        candidate_pool = sorted(
            run_candidates[:240],
            key=lambda r: (int(r["start"]), int(r["end"]), -float(r["score"])),
        )

        # 有界动态规划选择不重叠题块，避免自动识别时组合搜索卡死 UI。
        # state: (已选块数, 已覆盖题数, 最右 x 组索引) -> (score, runs)
        states = {(0, 0, -1): (0.0, [])}
        for run in candidate_pool:
            row_count = len(run["rows"])
            if row_count <= 0 or row_count > question_count:
                continue
            snapshot = list(states.items())
            for (used_blocks, used_rows, last_end), (score, chosen) in snapshot:
                if used_blocks >= block_count:
                    continue
                if int(run["start"]) <= last_end:
                    continue
                next_rows = used_rows + row_count
                if next_rows > question_count:
                    continue
                next_key = (used_blocks + 1, next_rows, int(run["end"]))
                next_score = score + float(run["score"]) + float(run["cell_count"]) * 10.0
                old = states.get(next_key)
                if old is None or next_score > old[0]:
                    states[next_key] = (next_score, chosen + [run])

            if len(states) > 5000:
                # 保留每个 (块数, 题数) 下的高分状态，控制极端模板耗时。
                grouped = {}
                for key, value in states.items():
                    group_key = (key[0], key[1])
                    grouped.setdefault(group_key, []).append((key, value))
                trimmed = {}
                for items in grouped.values():
                    items.sort(key=lambda item: item[1][0], reverse=True)
                    for key, value in items[:20]:
                        trimmed[key] = value
                states = trimmed

        best_combo = None
        best_score = -float("inf")
        for (used_blocks, used_rows, _), (score, chosen) in states.items():
            if used_blocks == block_count and used_rows == question_count:
                if score > best_score:
                    best_score = score
                    best_combo = chosen

        if best_combo is None:
            # 如果候选圆有少量误检，允许从行数过多的题块中截取连续行。
            for run in candidate_pool:
                if len(run["rows"]) >= question_count:
                    trimmed = dict(run)
                    trimmed["rows"] = run["rows"][:question_count]
                    best_combo = [trimmed]
                    break

        if best_combo is None:
            matched_rows = max((len(r["rows"]) for r in candidate_pool), default=0)
            return None, float("inf"), matched_rows, question_count

        best_combo.sort(key=lambda r: float(r["centers"][0]))
        questions = []
        qid = 1
        total_error = 0.0
        for run in best_combo:
            total_error += float(run["error"])
            for row in run["rows"]:
                questions.extend(self._build_questions_from_rows(
                    [row], option_labels, img_w, img_h, qid
                ))
                qid += 1

        if len(questions) != question_count:
            return None, float("inf"), len(questions), question_count

        return questions, total_error, question_count, question_count

    def _fit_single_block_grid(
        self,
        candidates: List[dict],
        question_count: int,
        option_labels: List[str],
        img_w: int, img_h: int,
        start_qid: int = 1,
    ) -> Tuple[Optional[List[dict]], float, int, int]:
        """对一组候选框做规则网格拟合，返回 questions 列表。

        与 _fit_regular_grid_single_column 等价，但返回格式更适合多块场景。

        返回: (questions_list, total_error, matched, expected)
              失败时 questions_list=None
        """
        n_cols = len(option_labels)
        n_rows = question_count
        expected_total = n_rows * n_cols
        min_required = n_rows * 2

        if len(candidates) < min_required:
            return None, float("inf"), len(candidates), min_required

        flexible_qs, flexible_err, flexible_match, flexible_expected = (
            self._fit_flexible_layout(
                candidates, question_count, option_labels,
                img_w, img_h, block_count=1,
            )
        )
        if flexible_qs is not None:
            return flexible_qs, flexible_err, flexible_match, flexible_expected

        runs, _ = self._find_option_column_runs(
            candidates, question_count, option_labels, img_w, block_count=1
        )
        if runs:
            return self._fit_block_with_columns(
                candidates, runs[0]["centers"], question_count, option_labels,
                img_w, img_h, start_qid=start_qid,
            )

        # ---- x 列聚类 ----
        xs = np.array([c["cx"] for c in candidates], dtype=np.float64)
        col_centers = self._kmeans_1d(xs, n_cols)

        # ---- x 容差过滤 ----
        avg_w = float(np.mean([c["w"] for c in candidates])) if candidates else 40.0
        avg_h = float(np.mean([c["h"] for c in candidates])) if candidates else 40.0
        x_tol = max(avg_w * 1.2, img_w * 0.025)
        filtered = [c for c in candidates
                    if float(np.min(np.abs(col_centers - c["cx"]))) <= x_tol]

        # ---- y 间隙去离群 ----
        if len(filtered) > expected_total:
            all_ys = np.array([c["cy"] for c in filtered])
            sy = np.sort(all_ys)
            gaps = np.diff(sy)
            if len(gaps) > 0:
                split_y = sy[int(np.argmax(gaps))] + np.max(gaps) / 2.0
                lower = [c for c in filtered if c["cy"] < split_y]
                upper = [c for c in filtered if c["cy"] >= split_y]
                if len(upper) >= expected_total:
                    filtered = upper
                elif len(lower) >= expected_total:
                    filtered = lower

        if len(filtered) < expected_total:
            return None, float("inf"), 0, expected_total

        # ---- row_step 估算 ----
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
        row_step = float(np.median(all_steps)) if all_steps else (
            (max(c["cy"] for c in filtered) - min(c["cy"] for c in filtered)) / max(n_rows - 1, 1)
        )

        # ---- 搜索最佳 y_start ----
        ys_all = sorted(set(round(c["cy"], 1) for c in filtered if c["cy"] < img_h * 0.4))
        if not ys_all:
            ys_all = sorted(set(round(c["cy"], 1) for c in filtered))
        step_candidates = [row_step * s for s in [0.96, 0.98, 1.0, 1.02, 1.04]]
        match_tol = max(avg_w, avg_h) * 1.8

        best_grid = None
        best_score = -1.0
        best_total_err = float("inf")
        best_matched = 0

        for y_start in ys_all:
            for step in step_candidates:
                row_centers = np.array(
                    [y_start + i * step for i in range(n_rows)], dtype=np.float64
                )
                used = [False] * len(filtered)
                matched = 0
                total_dist = 0.0
                grid = [[None for _ in range(n_cols)] for _ in range(n_rows)]

                for ri in range(n_rows):
                    for ci in range(n_cols):
                        gx, gy = col_centers[ci], row_centers[ri]
                        best_idx, best_d = -1, float("inf")
                        for idx, c in enumerate(filtered):
                            if used[idx]:
                                continue
                            d = np.sqrt((c["cx"] - gx) ** 2 + (c["cy"] - gy) ** 2)
                            if d < best_d:
                                best_d = d; best_idx = idx
                        if best_idx >= 0 and best_d <= match_tol:
                            grid[ri][ci] = filtered[best_idx]
                            used[best_idx] = True
                            matched += 1; total_dist += best_d

                score = matched * 1000 - total_dist
                if score > best_score:
                    best_score = score; best_grid = grid
                    best_total_err = total_dist; best_matched = matched

        if best_grid is None:
            return None, float("inf"), 0, expected_total

        # ---- 构建 questions ----
        questions = []
        for ri, row in enumerate(best_grid):
            q_id = start_qid + ri
            opts = {}
            for ci, cand in enumerate(row):
                if cand is None:
                    return None, float("inf"), best_matched, expected_total
                opt_label = option_labels[ci]
                r = cand.get("r", max(cand["w"], cand["h"]) / 2.0)
                cx, cy = cand["cx"], cand["cy"]
                half = int(r + max(4, int(r * self.ROI_PADDING_RATIO)))
                opts[opt_label] = {
                    "x": max(0, int(cx - half)),
                    "y": max(0, int(cy - half)),
                    "w": min(half * 2, img_w - max(0, int(cx - half))),
                    "h": min(half * 2, img_h - max(0, int(cy - half))),
                }
            questions.append({"id": q_id, "options": opts})

        return questions, best_total_err, best_matched, expected_total

    # ==================== 多列分块拟合 ====================

    def _fit_multi_column_blocks(
        self,
        candidates: List[dict],
        question_count: int,
        option_labels: List[str],
        img_w: int, img_h: int,
        block_count: int = 1,
    ) -> Tuple[Optional[List[dict]], float, int, int]:
        """将候选框按 x 分 block_count 个块，每块独立拟合。

        返回: (all_questions, total_error, matched, expected)
        """
        n_cols = len(option_labels)
        expected_total = question_count * n_cols

        if block_count <= 1:
            return self._fit_single_block_grid(
                candidates, question_count, option_labels, img_w, img_h, 1
            )

        column_runs, _ = self._find_option_column_runs(
            candidates, question_count, option_labels, img_w, block_count
        )
        if column_runs:
            block_q_counts = self._question_counts_by_block(question_count, block_count)

            # 逐块拟合
            all_questions = []
            total_matched = 0
            total_error = 0.0
            qid_offset = 1

            for bi, run in enumerate(column_runs):
                col_centers = run["centers"]
                avg_w = float(np.mean([c["w"] for c in candidates])) if candidates else 40.0
                x_tol = max(avg_w * 1.15, img_w * 0.012)
                block_candidates = [
                    c for c in candidates
                    if float(np.min(np.abs(col_centers - c["cx"]))) <= x_tol
                ]
                b_qs, b_err, b_match, b_exp = self._fit_block_with_columns(
                    block_candidates, col_centers, block_q_counts[bi], option_labels,
                    img_w, img_h, start_qid=qid_offset,
                )
                if b_qs is None:
                    break
                all_questions.extend(b_qs)
                total_matched += b_match
                total_error += b_err
                qid_offset += block_q_counts[bi]
            else:
                return all_questions, total_error, total_matched, expected_total

        flexible_qs, flexible_err, flexible_match, flexible_expected = (
            self._fit_flexible_layout(
                candidates, question_count, option_labels,
                img_w, img_h, block_count=block_count,
            )
        )
        if flexible_qs is not None:
            return flexible_qs, flexible_err, flexible_match, flexible_expected

        return None, float("inf"), 0, expected_total

    # ==================== 布局自动识别 ====================

    def auto_detect_layout(
        self,
        candidates: List[dict],
        question_count: int,
        option_labels: List[str],
        img_w: int, img_h: int,
    ) -> Tuple[Optional[List[dict]], str, dict]:
        """自动尝试 1/2/3 列布局，返回最佳结果。

        返回: (questions, layout_name, debug)
        """
        n_cols = len(option_labels)
        expected_total = question_count * n_cols

        max_blocks = min(4, question_count)
        trial_layouts = [
            (
                {1: "single_column", 2: "double_column", 3: "triple_column"}.get(
                    block_count, f"{block_count}_column"
                ),
                block_count,
            )
            for block_count in range(1, max_blocks + 1)
        ]

        best_layout = "single_column"
        best_questions = None
        best_score = -1.0
        debug = {"trials": []}

        for layout_name, block_count in trial_layouts:
            qs, total_err, matched, expected = self._fit_multi_column_blocks(
                candidates, question_count, option_labels,
                img_w, img_h, block_count=block_count,
            )
            missing = expected - matched
            # 评分: matched 满分 + missing 重罚 - error 轻微扣分
            score = matched * 10000 - missing * 5000 - total_err
            trial = {
                "layout": layout_name,
                "blocks": block_count,
                "matched": matched,
                "expected": expected,
                "missing": missing,
                "error": round(total_err, 1),
                "score": round(score, 1),
            }
            debug["trials"].append(trial)
            print(f"[LAYOUT DEBUG] try {layout_name} (blocks={block_count}) "
                  f"matched={matched}/{expected} missing={missing} "
                  f"err={total_err:.0f} score={score:.0f}")

            if qs is not None and score > best_score:
                best_score = score
                best_questions = qs
                best_layout = layout_name

        # 封装最终选择
        chosen = [t for t in debug["trials"] if t["layout"] == best_layout][0]
        debug["chosen"] = best_layout
        print(f"[LAYOUT DEBUG] chosen layout={best_layout} "
              f"score={best_score:.0f} matched={chosen['matched']}/{chosen['expected']}")

        if best_questions is None or chosen["matched"] < chosen["expected"] * 0.95:
            return None, best_layout, debug

        return best_questions, best_layout, debug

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
        user_options = [str(o).upper() for o in valid_options]
        valid_options = user_options
        expected_total = question_count * len(valid_options)
        min_required = question_count * 2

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

        if n_merged < min_required:
            diag = [
                f"检测到的选项框数量不足。",
                f"选项形状: {option_shape}",
                f"至少需要: {min_required} 个（{question_count}题×每题至少2选项）",
                f"图片: {img_w}×{img_h}",
            ]
            if option_shape == "square":
                diag.append(f"方框检测: {n_contour} | 合并: {n_merged}")
            else:
                diag.append(f"Hough: {n_hough} | Contour: {n_contour} | 合并: {n_merged}")
            if contour_stats:
                diag += [f"轮廓过滤: {contour_stats}"]
            return None, None, "\n".join(diag)

        # 规则网格拟合（支持自动识别 / 单列 / 双列 / 三列）
        detected_layout = layout_mode
        if layout_mode in ("自动识别", ""):
            questions, detected_layout, debug = self.auto_detect_layout(
                merged, question_count, valid_options, img_w, img_h,
            )
        elif layout_mode in ("双列纵向", "三列纵向"):
            block_count = 2 if layout_mode == "双列纵向" else 3
            questions, _, matched, expected = self._fit_multi_column_blocks(
                merged, question_count, valid_options,
                img_w, img_h, block_count=block_count,
            )
            debug = {"matched": matched, "expected": expected}
            if questions is None or matched < expected * 0.95:
                diag = [
                    f"行列聚类失败（{layout_mode}）。",
                    f"选项形状: {option_shape}",
                    f"匹配: {matched}/{expected}",
                    f"候选: Hough={n_hough} Contour={n_contour} 合并={n_merged}",
                    f"图片: {img_w}×{img_h}",
                ]
                return None, None, "\n".join(diag)
        else:
            # 传统单列纵向路径（向后兼容）
            questions, _, matched, expected = self._fit_multi_column_blocks(
                merged, question_count, valid_options,
                img_w, img_h, block_count=1,
            )
            debug = {"matched": matched, "expected": expected}
            if questions is None or matched < expected * 0.95:
                diag = [
                    f"行列聚类失败（{layout_mode}）。",
                    f"选项形状: {option_shape}",
                    f"匹配: {matched}/{expected}",
                    f"候选: Hough={n_hough} Contour={n_contour} 合并={n_merged}",
                    f"图片: {img_w}×{img_h}",
                ]
                return None, None, "\n".join(diag)

        if questions is None:
            trials = debug.get("trials", [])
            diag = [
                f"行列聚类失败。",
                f"选项形状: {option_shape}",
                f"候选: Hough={n_hough} Contour={n_contour} 合并={n_merged}",
                f"图片: {img_w}×{img_h}",
            ]
            for t in trials:
                diag.append(
                    f"  {t['layout']}: matched={t['matched']}/{t['expected']} "
                    f"score={t['score']}"
                )
            if "chosen" in debug:
                diag.append(f"尝试选择: {debug['chosen']}")
            return None, None, "\n".join(diag)

        # questions 已在拟合阶段构建完毕，直接使用
        used_labels = []
        for opt in valid_options:
            if any(opt in q.get("options", {}) for q in questions):
                used_labels.append(opt)
        if not used_labels:
            used_labels = list(user_options or valid_options)

        config = {
            "template": {"width": img_w, "height": img_h},
            "layout_mode": detected_layout,
            "option_shape": option_shape,
            "option_labels": used_labels,
            "question_count": question_count,
            "question_types": {str(q["id"]): "single" for q in questions},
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
