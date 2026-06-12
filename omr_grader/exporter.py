# 文件路径: omr_pyqt_grader/omr_grader/exporter.py
# 功能: 批量阅卷结果导出（Excel / CSV），纯逻辑模块，不涉及 UI

import os
import sys

import pandas as pd

# 导出字段顺序
EXPORT_COLUMNS = [
    "序号",
    "文件名",
    "识别状态",
    "得分",
    "正确题数",
    "总题数",
    "错题",
    "需复核",
    "错误信息",
]


def ensure_results_dir() -> str:
    """创建并返回 results/ 目录的绝对路径。

    兼容普通 Python 运行与 PyInstaller 打包：
      - 普通运行：项目根目录（main.py 所在目录）下的 results/
      - PyInstaller：exe 所在目录下的 results/
    """
    if getattr(sys, "frozen", False):
        base = os.path.dirname(sys.executable)
    else:
        # exporter.py 位于 omr_grader/ 子目录，项目根目录为上一层
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base, "results")
    os.makedirs(results_dir, exist_ok=True)
    return os.path.abspath(results_dir)


def export_results_to_excel(rows: list, save_path: str) -> None:
    """将阅卷结果导出为 .xlsx 文件（使用 pandas + openpyxl）。

    参数:
        rows: 每条记录为一个 dict，键名对应 EXPORT_COLUMNS
        save_path: 保存路径（含 .xlsx 后缀）

    异常:
        ValueError: rows 为空时抛出
        OSError: 文件写入失败时抛出
    """
    if not rows:
        raise ValueError("没有可导出的阅卷结果")

    df = pd.DataFrame(rows)

    # 确保列顺序与 EXPORT_COLUMNS 一致，只保留实际存在的列
    available_cols = [c for c in EXPORT_COLUMNS if c in df.columns]
    df = df[available_cols]

    # 确保保存路径的父目录存在
    save_dir = os.path.dirname(os.path.abspath(save_path))
    os.makedirs(save_dir, exist_ok=True)

    df.to_excel(save_path, index=False, engine="openpyxl")


def export_results_to_csv(rows: list, save_path: str) -> None:
    """将阅卷结果导出为 .csv 文件（utf-8-sig 编码，Excel 打开无乱码）。

    参数:
        rows: 每条记录为一个 dict，键名对应 EXPORT_COLUMNS
        save_path: 保存路径（含 .csv 后缀）

    异常:
        ValueError: rows 为空时抛出
        OSError: 文件写入失败时抛出
    """
    if not rows:
        raise ValueError("没有可导出的阅卷结果")

    df = pd.DataFrame(rows)

    available_cols = [c for c in EXPORT_COLUMNS if c in df.columns]
    df = df[available_cols]

    save_dir = os.path.dirname(os.path.abspath(save_path))
    os.makedirs(save_dir, exist_ok=True)

    df.to_csv(save_path, index=False, encoding="utf-8-sig")
