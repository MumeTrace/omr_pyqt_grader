# 文件路径: omr_pyqt_grader/omr_grader/ui_main.py
# 功能: PyQt5 主界面 — 模板配置管理 + 半自动标定 + 选项配置 + 单张/批量阅卷

import os
import time
from typing import Optional, List

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .answer_parser import parse_answer
from .omr_core import OMRGrader
from .template_calibrator import TemplateCalibrator
from .app_paths import (
    resource_path,
    load_settings,
    save_settings,
    get_builtin_template_path,
    get_user_template_path,
    get_user_answer_card_path,
    safe_copy_image,
    safe_delete_file,
    get_template_profiles_dir,
    get_template_profile_dir,
    get_template_profile_image_path,
    get_template_profile_config_path,
    list_template_profiles,
    delete_template_profile,
)

from .exporter import ensure_results_dir, export_results_to_excel, export_results_to_csv


# ==================== QSS 主题样式 ====================

LIGHT_THEME = """
QWidget {
    background-color: #F5F6FA;
    color: #2C3E50;
    font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 14px;
}
QScrollArea { border: none; background-color: #F5F6FA; }
QDialog { background-color: #F5F6FA; }
QGroupBox {
    border: 1px solid #D5D8DC;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 18px;
    font-weight: bold;
    background-color: #FFFFFF;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #2C3E50;
}
QLineEdit {
    border: 1px solid #D5D8DC; border-radius: 6px;
    padding: 8px 12px; background-color: #FFFFFF;
    font-size: 16px; letter-spacing: 2px;
}
QLineEdit:focus { border-color: #3498DB; }
QComboBox {
    border: 1px solid #D5D8DC; border-radius: 6px;
    padding: 6px 12px; background-color: #FFFFFF; font-size: 14px;
}
QComboBox:hover { border-color: #3498DB; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox QAbstractItemView {
    border: 1px solid #D5D8DC; border-radius: 4px;
    background-color: #FFFFFF; selection-background-color: #3498DB;
    selection-color: white;
}
QSpinBox {
    border: 1px solid #D5D8DC; border-radius: 6px;
    padding: 6px 12px; background-color: #FFFFFF; font-size: 14px;
}
QSpinBox:focus { border-color: #3498DB; }
QPushButton {
    border: none; border-radius: 6px;
    padding: 10px 20px; font-weight: bold; font-size: 14px;
}
QPushButton#primaryBtn { background-color: #3498DB; color: white; }
QPushButton#primaryBtn:hover { background-color: #2980B9; }
QPushButton#successBtn { background-color: #27AE60; color: white; }
QPushButton#successBtn:hover { background-color: #229954; }
QPushButton#uploadBtn { background-color: #8E44AD; color: white; }
QPushButton#uploadBtn:hover { background-color: #7D3C98; }
QPushButton#secondaryBtn { background-color: #95A5A6; color: white; }
QPushButton#secondaryBtn:hover { background-color: #7F8C8D; }
QPushButton#dangerBtn { background-color: #E74C3C; color: white; }
QPushButton#dangerBtn:hover { background-color: #C0392B; }
QPushButton#themeBtn { background-color: #7F8C8D; color: white; }
QPushButton#themeBtn:hover { background-color: #95A5A6; }
QPushButton#batchBtn { background-color: #E67E22; color: white; }
QPushButton#batchBtn:hover { background-color: #D35400; }
QPushButton#exportBtn { background-color: #17A589; color: white; }
QPushButton#exportBtn:hover { background-color: #148F77; }
QPushButton#exportBtn:disabled { background-color: #AAB7B8; color: #E5E7E9; }
QLabel#scoreLabel { font-size: 28px; font-weight: bold; color: #27AE60; padding: 8px 0px; }
QLabel#warnLabel { font-size: 16px; font-weight: bold; color: #E74C3C; }
QLabel#infoLabel { font-size: 14px; color: #2C3E50; padding: 4px 0px; }
QTableWidget {
    border: 1px solid #D5D8DC; border-radius: 6px;
    background-color: #FFFFFF; gridline-color: #E5E7E9; font-size: 13px;
}
QTableWidget::item { padding: 4px 8px; }
QHeaderView::section {
    background-color: #EBF5FB; color: #2C3E50; font-weight: bold;
    padding: 6px 8px; border: 1px solid #D5D8DC; border-bottom: 2px solid #3498DB;
}
QSplitter::handle { background-color: #D5D8DC; width: 2px; }
"""

DARK_THEME = """
QWidget {
    background-color: #2C3E50;
    color: #ECF0F1;
    font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 14px;
}
QScrollArea { border: none; background-color: #2C3E50; }
QDialog { background-color: #2C3E50; }
QGroupBox {
    border: 1px solid #4A5568; border-radius: 8px;
    margin-top: 12px; padding-top: 18px; font-weight: bold;
    background-color: #34495E;
}
QGroupBox::title {
    subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #ECF0F1;
}
QLineEdit {
    border: 1px solid #4A5568; border-radius: 6px;
    padding: 8px 12px; background-color: #3D566E;
    color: #ECF0F1; font-size: 16px; letter-spacing: 2px;
}
QLineEdit:focus { border-color: #5DADE2; }
QComboBox {
    border: 1px solid #4A5568; border-radius: 6px;
    padding: 6px 12px; background-color: #3D566E;
    color: #ECF0F1; font-size: 14px;
}
QComboBox:hover { border-color: #5DADE2; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox QAbstractItemView {
    border: 1px solid #4A5568; border-radius: 4px;
    background-color: #3D566E; color: #ECF0F1;
    selection-background-color: #2980B9; selection-color: white;
}
QSpinBox {
    border: 1px solid #4A5568; border-radius: 6px;
    padding: 6px 12px; background-color: #3D566E;
    color: #ECF0F1; font-size: 14px;
}
QSpinBox:focus { border-color: #5DADE2; }
QPushButton {
    border: none; border-radius: 6px;
    padding: 10px 20px; font-weight: bold; font-size: 14px;
}
QPushButton#primaryBtn { background-color: #2980B9; color: white; }
QPushButton#primaryBtn:hover { background-color: #3498DB; }
QPushButton#successBtn { background-color: #229954; color: white; }
QPushButton#successBtn:hover { background-color: #27AE60; }
QPushButton#uploadBtn { background-color: #7D3C98; color: white; }
QPushButton#uploadBtn:hover { background-color: #8E44AD; }
QPushButton#secondaryBtn { background-color: #566573; color: white; }
QPushButton#secondaryBtn:hover { background-color: #6C7A89; }
QPushButton#dangerBtn { background-color: #C0392B; color: white; }
QPushButton#dangerBtn:hover { background-color: #E74C3C; }
QPushButton#themeBtn { background-color: #95A5A6; color: #2C3E50; }
QPushButton#themeBtn:hover { background-color: #BDC3C7; }
QPushButton#batchBtn { background-color: #D35400; color: white; }
QPushButton#batchBtn:hover { background-color: #E67E22; }
QPushButton#exportBtn { background-color: #1ABC9C; color: white; }
QPushButton#exportBtn:hover { background-color: #17A589; }
QPushButton#exportBtn:disabled { background-color: #566573; color: #85929E; }
QLabel#scoreLabel { font-size: 28px; font-weight: bold; color: #2ECC71; padding: 8px 0px; }
QLabel#warnLabel { font-size: 16px; font-weight: bold; color: #E74C3C; }
QLabel#infoLabel { font-size: 14px; color: #ECF0F1; padding: 4px 0px; }
QTableWidget {
    border: 1px solid #4A5568; border-radius: 6px;
    background-color: #3D566E; gridline-color: #4A5568; font-size: 13px;
}
QTableWidget::item { padding: 4px 8px; color: #ECF0F1; }
QHeaderView::section {
    background-color: #2C3E50; color: #5DADE2; font-weight: bold;
    padding: 6px 8px; border: 1px solid #4A5568; border-bottom: 2px solid #5DADE2;
}
QSplitter::handle { background-color: #4A5568; width: 2px; }
"""


# ==================== 可点击预览标签 ====================

class ClickablePreviewLabel(QLabel):
    """支持鼠标点击的预览标签，发射归一化点击坐标 (rx, ry)。"""

    roi_clicked = pyqtSignal(float, float)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            pixmap = self.pixmap()
            if pixmap is not None:
                pw, ph = pixmap.width(), pixmap.height()
                lw, lh = self.width(), self.height()
                ox = (lw - pw) / 2.0 if lw > pw else 0
                oy = (lh - ph) / 2.0 if lh > ph else 0
                rx = (event.x() - ox) / max(pw, 1)
                ry = (event.y() - oy) / max(ph, 1)
                if 0 <= rx <= 1 and 0 <= ry <= 1:
                    self.roi_clicked.emit(rx, ry)
        super().mousePressEvent(event)


# ==================== 模板标定对话框 ====================

class TemplateCalibrationDialog(QDialog):
    """半自动模板标定对话框。

    老师输入参数 → 上传空白模板 → 自动检测 ROI → 预览确认 → 保存配置。
    """

    PRESET_OPTIONS = {
        "A-D 四选项": ["A", "B", "C", "D"],
        "A-E 五选项": ["A", "B", "C", "D", "E"],
        "A-F 六选项": ["A", "B", "C", "D", "E", "F"],
        "A-G 七选项": ["A", "B", "C", "D", "E", "F", "G"],
        "A-H 八选项": ["A", "B", "C", "D", "E", "F", "G", "H"],
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("新建模板配置 — 半自动标定")
        self.setMinimumSize(850, 720)
        self.resize(950, 780)

        # 状态
        self.template_image_path: str = ""
        self.template_img: Optional[np.ndarray] = None
        self.detected_config: Optional[dict] = None
        self.preview_image: Optional[np.ndarray] = None
        self.selected_roi: Optional[tuple] = None  # (q_id, opt_label)
        self._preview_scale: float = 1.0
        self.calibrator = TemplateCalibrator()

        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(8)

        # 名称
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("模板名称:"))
        self.input_name = QLineEdit()
        self.input_name.setPlaceholderText("如: 英语五选项20题")
        name_row.addWidget(self.input_name)
        main_layout.addLayout(name_row)

        # 上传模板图片
        upload_row = QHBoxLayout()
        self.btn_upload = QPushButton("上传空白模板图片")
        self.btn_upload.setObjectName("uploadBtn")
        self.btn_upload.clicked.connect(self._on_upload)
        upload_row.addWidget(self.btn_upload)
        self.upload_status = QLabel("未选择")
        upload_row.addWidget(self.upload_status)
        upload_row.addStretch()
        main_layout.addLayout(upload_row)

        # 题目数量 + 选项集合
        param_row = QHBoxLayout()

        param_row.addWidget(QLabel("题目数量:"))
        self.spin_question_count = QSpinBox()
        self.spin_question_count.setRange(1, 200)
        self.spin_question_count.setValue(20)
        param_row.addWidget(self.spin_question_count)

        param_row.addSpacing(12)
        param_row.addWidget(QLabel("选项:"))
        self.combo_options = QComboBox()
        self.combo_options.addItems(list(self.PRESET_OPTIONS.keys()) + ["自定义"])
        self.combo_options.currentTextChanged.connect(self._on_option_type_changed)
        param_row.addWidget(self.combo_options)

        self.input_custom_options = QLineEdit()
        self.input_custom_options.setPlaceholderText("如: ABCDE")
        self.input_custom_options.setMaxLength(20)
        self.input_custom_options.setMaximumWidth(100)
        self.input_custom_options.setVisible(False)
        param_row.addWidget(self.input_custom_options)

        param_row.addStretch()
        main_layout.addLayout(param_row)

        # 选项形状 + 布局模式
        shape_layout_row = QHBoxLayout()
        shape_layout_row.addWidget(QLabel("选项形状:"))
        self.combo_shape = QComboBox()
        self.combo_shape.addItems(["圆圈", "方框"])
        shape_layout_row.addWidget(self.combo_shape)
        shape_layout_row.addSpacing(16)
        shape_layout_row.addWidget(QLabel("排列方式:"))
        self.combo_layout = QComboBox()
        self.combo_layout.addItems(["自动识别", "单列纵向", "双列纵向", "三列纵向"])
        shape_layout_row.addWidget(self.combo_layout)
        shape_layout_row.addStretch()
        main_layout.addLayout(shape_layout_row)

        # 题型设置
        qtype_row = QHBoxLayout()
        qtype_row.addWidget(QLabel("题型:"))
        self.combo_qtype_mode = QComboBox()
        self.combo_qtype_mode.addItems(["全部单选", "全部多选", "范围设置"])
        self.combo_qtype_mode.currentTextChanged.connect(self._on_qtype_mode_changed)
        qtype_row.addWidget(self.combo_qtype_mode)
        qtype_row.addStretch()
        main_layout.addLayout(qtype_row)

        # 范围设置容器（默认隐藏）
        self._qtype_range_rows = []  # 每项: (from_spin, to_spin, type_combo, del_btn)
        self._qtype_range_container = QWidget()
        self._qtype_range_container.setVisible(False)
        range_v = QVBoxLayout(self._qtype_range_container)
        range_v.setContentsMargins(0, 4, 0, 0)
        range_v.setSpacing(4)
        self._qtype_range_list = QVBoxLayout()
        self._qtype_range_list.setSpacing(3)
        range_v.addLayout(self._qtype_range_list)
        btn_add = QPushButton("+ 添加范围")
        btn_add.setObjectName("secondaryBtn")
        btn_add.clicked.connect(self._on_add_qtype_range)
        range_v.addWidget(btn_add)
        main_layout.addWidget(self._qtype_range_container)

        # 操作按钮行
        btn_row = QHBoxLayout()

        self.btn_detect = QPushButton("自动检测选项区域")
        self.btn_detect.setObjectName("primaryBtn")
        self.btn_detect.clicked.connect(self._on_detect)
        btn_row.addWidget(self.btn_detect)

        self.btn_save = QPushButton("保存模板配置")
        self.btn_save.setObjectName("successBtn")
        self.btn_save.clicked.connect(self._on_save)
        self.btn_save.setEnabled(False)
        btn_row.addWidget(self.btn_save)

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setObjectName("secondaryBtn")
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)

        main_layout.addLayout(btn_row)

        # 状态提示
        self.detect_status = QLabel("请上传空白模板图片后点击「自动检测」")
        self.detect_status.setWordWrap(True)
        self.detect_status.setObjectName("infoLabel")
        main_layout.addWidget(self.detect_status)

        # 编辑工具区
        edit_group = QHBoxLayout()
        self.roi_selection_label = QLabel("当前选中：无")
        self.roi_selection_label.setObjectName("infoLabel")
        self.roi_selection_label.setMinimumWidth(180)
        edit_group.addWidget(self.roi_selection_label)

        edit_group.addWidget(QLabel("题号:"))
        self.spin_edit_qid = QSpinBox()
        self.spin_edit_qid.setRange(1, 200)
        self.spin_edit_qid.setValue(1)
        self.spin_edit_qid.setMaximumWidth(60)
        edit_group.addWidget(self.spin_edit_qid)

        edit_group.addWidget(QLabel("选项:"))
        self.combo_edit_opt = QComboBox()
        self.combo_edit_opt.setMaximumWidth(60)
        edit_group.addWidget(self.combo_edit_opt)
        main_layout.addLayout(edit_group)

        # 编辑按钮行 1
        edit_btn1 = QHBoxLayout()
        btn_style = "secondaryBtn"
        self.btn_move_left = QPushButton("左移")
        self.btn_move_left.setObjectName(btn_style)
        self.btn_move_left.clicked.connect(lambda: self._nudge_roi(-5, 0))
        edit_btn1.addWidget(self.btn_move_left)

        self.btn_move_right = QPushButton("右移")
        self.btn_move_right.setObjectName(btn_style)
        self.btn_move_right.clicked.connect(lambda: self._nudge_roi(5, 0))
        edit_btn1.addWidget(self.btn_move_right)

        self.btn_move_up = QPushButton("上移")
        self.btn_move_up.setObjectName(btn_style)
        self.btn_move_up.clicked.connect(lambda: self._nudge_roi(0, -5))
        edit_btn1.addWidget(self.btn_move_up)

        self.btn_move_down = QPushButton("下移")
        self.btn_move_down.setObjectName(btn_style)
        self.btn_move_down.clicked.connect(lambda: self._nudge_roi(0, 5))
        edit_btn1.addWidget(self.btn_move_down)

        self.btn_enlarge = QPushButton("放大")
        self.btn_enlarge.setObjectName(btn_style)
        self.btn_enlarge.clicked.connect(lambda: self._resize_roi(2))
        edit_btn1.addWidget(self.btn_enlarge)

        self.btn_shrink = QPushButton("缩小")
        self.btn_shrink.setObjectName(btn_style)
        self.btn_shrink.clicked.connect(lambda: self._resize_roi(-2))
        edit_btn1.addWidget(self.btn_shrink)

        edit_btn1.addStretch()
        main_layout.addLayout(edit_btn1)

        # 编辑按钮行 2
        edit_btn2 = QHBoxLayout()
        self.btn_delete_roi = QPushButton("删除选中框")
        self.btn_delete_roi.setObjectName("dangerBtn")
        self.btn_delete_roi.clicked.connect(self._on_delete_roi)
        edit_btn2.addWidget(self.btn_delete_roi)

        self.btn_add_roi = QPushButton("新增选项框")
        self.btn_add_roi.setObjectName("primaryBtn")
        self.btn_add_roi.clicked.connect(self._on_add_roi)
        edit_btn2.addWidget(self.btn_add_roi)

        edit_btn2.addStretch()
        main_layout.addLayout(edit_btn2)

        # 预览区域（可点击）
        self.preview_label = ClickablePreviewLabel()
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumHeight(300)
        self.preview_label.setStyleSheet(
            "border: 1px dashed #AAA; border-radius: 6px;"
        )
        self.preview_label.setText("预览区域")
        self.preview_label.roi_clicked.connect(self._on_preview_clicked)
        main_layout.addWidget(self.preview_label, stretch=1)

    # ---- 编辑工具方法 ----

    def _update_option_combo(self, opts: list):
        """更新选项下拉框。"""
        self.combo_edit_opt.clear()
        self.combo_edit_opt.addItems(opts)

    def _on_preview_clicked(self, rx: float, ry: float):
        """预览图点击 → 查找最近的 ROI。"""
        if self.detected_config is None or self.template_img is None:
            return
        tw = self.detected_config["template"]["width"]
        th = self.detected_config["template"]["height"]
        tx = int(rx * tw)
        ty = int(ry * th)

        best_roi = None
        best_dist = float("inf")
        for q in self.detected_config.get("questions", []):
            for opt_label, roi in q["options"].items():
                cx = roi["x"] + roi["w"] / 2.0
                cy = roi["y"] + roi["h"] / 2.0
                d = (cx - tx) ** 2 + (cy - ty) ** 2
                if d < best_dist:
                    best_dist = d
                    best_roi = (q["id"], opt_label)

        max_dist = (max(tw, th) * 0.05) ** 2
        if best_roi and best_dist < max_dist:
            self.selected_roi = best_roi
            self.spin_edit_qid.setValue(best_roi[0])
            idx = self.combo_edit_opt.findText(best_roi[1])
            if idx >= 0:
                self.combo_edit_opt.setCurrentIndex(idx)
            self.roi_selection_label.setText(
                f"当前选中：第 {best_roi[0]} 题 {best_roi[1]}")
        else:
            self.selected_roi = None
            self.roi_selection_label.setText("当前选中：无")

        self._refresh_editor_preview()

    def _get_roi(self, q_id, opt_label):
        """获取指定题号选项的 ROI dict。"""
        for q in self.detected_config.get("questions", []):
            if q["id"] == q_id:
                return q["options"].get(opt_label)
        return None

    def _nudge_roi(self, dx: int, dy: int):
        """移动选中 ROI。"""
        if self.selected_roi is None or self.detected_config is None:
            return
        roi = self._get_roi(*self.selected_roi)
        if roi is None:
            return
        tw = self.detected_config["template"]["width"]
        th = self.detected_config["template"]["height"]
        roi["x"] = max(0, min(roi["x"] + dx, tw - roi["w"]))
        roi["y"] = max(0, min(roi["y"] + dy, th - roi["h"]))
        self._refresh_editor_preview()

    def _resize_roi(self, dp: int):
        """调整选中 ROI 大小。"""
        if self.selected_roi is None or self.detected_config is None:
            return
        roi = self._get_roi(*self.selected_roi)
        if roi is None:
            return
        tw = self.detected_config["template"]["width"]
        th = self.detected_config["template"]["height"]
        new_w = max(10, roi["w"] + dp * 2)
        new_h = max(10, roi["h"] + dp * 2)
        cx = roi["x"] + roi["w"] / 2.0
        cy = roi["y"] + roi["h"] / 2.0
        roi["x"] = max(0, min(int(cx - new_w / 2), tw - new_w))
        roi["y"] = max(0, min(int(cy - new_h / 2), th - new_h))
        roi["w"] = new_w
        roi["h"] = new_h
        self._refresh_editor_preview()

    def _on_delete_roi(self):
        """删除选中 ROI。"""
        if self.selected_roi is None or self.detected_config is None:
            QMessageBox.warning(self, "提示", "请先在预览图上点击选中一个选项框")
            return
        q_id, opt_label = self.selected_roi
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除第 {q_id} 题 {opt_label} 的选项框吗？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        for q in self.detected_config.get("questions", []):
            if q["id"] == q_id:
                if opt_label in q["options"]:
                    del q["options"][opt_label]
                break
        self.selected_roi = None
        self.roi_selection_label.setText("当前选中：无")
        self._refresh_editor_preview()

    def _on_add_roi(self):
        """新增 ROI。"""
        if self.detected_config is None:
            return
        q_id = self.spin_edit_qid.value()
        opt_label = self.combo_edit_opt.currentText()
        if not opt_label:
            return

        # 检查是否已存在
        existing = self._get_roi(q_id, opt_label)
        if existing:
            reply = QMessageBox.question(
                self, "已存在",
                f"第 {q_id} 题 {opt_label} 选项框已存在，是否覆盖？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        # 计算默认尺寸（取已有 ROI 的平均值）
        all_w, all_h = [], []
        for q in self.detected_config.get("questions", []):
            for r in q["options"].values():
                all_w.append(r["w"])
                all_h.append(r["h"])
        avg_w = int(np.mean(all_w)) if all_w else 40
        avg_h = int(np.mean(all_h)) if all_h else 40
        tw = self.detected_config["template"]["width"]
        th = self.detected_config["template"]["height"]
        # 默认放在模板中央
        cx, cy = tw // 2, th // 2
        new_roi = {
            "x": max(0, cx - avg_w // 2),
            "y": max(0, cy - avg_h // 2),
            "w": avg_w,
            "h": avg_h,
        }

        # 找到或创建题目
        found = False
        for q in self.detected_config.get("questions", []):
            if q["id"] == q_id:
                q["options"][opt_label] = new_roi
                found = True
                break
        if not found:
            self.detected_config.setdefault("questions", []).append({
                "id": q_id, "options": {opt_label: new_roi},
            })

        self.selected_roi = (q_id, opt_label)
        self.spin_edit_qid.setValue(q_id)
        idx = self.combo_edit_opt.findText(opt_label)
        if idx >= 0:
            self.combo_edit_opt.setCurrentIndex(idx)
        self.roi_selection_label.setText(f"当前选中：第 {q_id} 题 {opt_label}")
        self._refresh_editor_preview()

    def _refresh_editor_preview(self):
        """重绘预览图 — 所有 ROI 绿框 + 选中 ROI 加粗红框。"""
        if self.template_img is None or self.detected_config is None:
            return
        img = self.template_img.copy()
        for q in self.detected_config.get("questions", []):
            for opt_label, roi in q["options"].items():
                x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
                is_sel = (self.selected_roi == (q["id"], opt_label))
                color = (0, 0, 255) if is_sel else (0, 200, 0)
                thick = 3 if is_sel else 1
                cv2.rectangle(img, (x, y), (x + w, y + h), color, thick)
                label = f"{q['id']}{opt_label}"
                tx, ty = x + w + 2, y + h // 2 + 5
                (tw2, th2), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
                cv2.rectangle(img, (tx - 1, ty - th2 - 2),
                              (tx + tw2 + 2, ty + 2), color, -1)
                cv2.putText(img, label, (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (255, 255, 255), 1)

        self.preview_image = img
        self._show_preview(img)

    # ---- 事件 ----

    def _on_option_type_changed(self, text: str):
        self.input_custom_options.setVisible(text == "自定义")

    def _on_qtype_mode_changed(self, text: str):
        self._qtype_range_container.setVisible(text == "范围设置")

    def _on_add_qtype_range(self):
        """添加一行范围设置: [从] ~ [到] [单选/多选] [删除]"""
        from PyQt5.QtWidgets import QSpacerItem, QSizePolicy
        row = QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(QLabel("从"))
        sp_from = QSpinBox()
        sp_from.setRange(1, 200)
        sp_from.setValue(1)
        sp_from.setMaximumWidth(60)
        row.addWidget(sp_from)
        row.addWidget(QLabel("至"))
        sp_to = QSpinBox()
        sp_to.setRange(1, 200)
        sp_to.setValue(1)
        sp_to.setMaximumWidth(60)
        row.addWidget(sp_to)
        combo = QComboBox()
        combo.addItems(["单选", "多选"])
        row.addWidget(combo)
        btn_del = QPushButton("×")
        btn_del.setMaximumWidth(28)
        btn_del.setObjectName("dangerBtn")
        btn_del.clicked.connect(lambda checked, r=row: self._on_del_qtype_range(r))
        row.addWidget(btn_del)
        row.addStretch()
        self._qtype_range_list.addLayout(row)
        self._qtype_range_rows.append((sp_from, sp_to, combo, row, btn_del))

    def _on_del_qtype_range(self, row_layout):
        """删除一行范围设置。"""
        for i, (s1, s2, cb, rl, _) in enumerate(self._qtype_range_rows):
            if rl is row_layout:
                # 清除 layout 中所有 widget
                while rl.count():
                    item = rl.takeAt(0)
                    w = item.widget()
                    if w:
                        w.deleteLater()
                    elif item.layout():
                        self._clear_layout(item.layout())
                self._qtype_range_list.removeItem(rl)
                self._qtype_range_rows.pop(i)
                break

    @staticmethod
    def _clear_layout(layout):
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w: w.deleteLater()
            elif item.layout(): TemplateCalibrationDialog._clear_layout(item.layout())

    def _build_question_types(self, q_count: int) -> dict:
        """根据当前题型设置生成 question_types dict。

        全部单选 → 全部 "single"
        全部多选 → 全部 "multiple"
        范围设置 → 按每行 [从, 至, 单选/多选] 叠加
        """
        mode = self.combo_qtype_mode.currentText()
        result = {}
        if mode == "全部多选":
            for q_id in range(1, q_count + 1):
                result[str(q_id)] = "multiple"
        elif mode == "范围设置":
            for sp_from, sp_to, combo, _, _ in self._qtype_range_rows:
                a = sp_from.value()
                b = sp_to.value()
                if a > b:
                    a, b = b, a
                a = max(1, a)
                b = min(b, q_count)
                qtype = "multiple" if combo.currentText() == "多选" else "single"
                for q_id in range(a, b + 1):
                    result[str(q_id)] = qtype
        return result

    def _get_valid_options(self) -> Optional[List[str]]:
        combo_text = self.combo_options.currentText()
        if combo_text in self.PRESET_OPTIONS:
            return list(self.PRESET_OPTIONS[combo_text])
        raw = self.input_custom_options.text().strip().upper()
        if not raw:
            return None
        # 解析自定义输入
        if "," in raw:
            parts = [p.strip() for p in raw.split(",") if p.strip()]
        elif " " in raw:
            parts = [p.strip() for p in raw.split(" ") if p.strip()]
        else:
            parts = list(raw)
        seen = set()
        result = []
        for ch in parts:
            if len(ch) == 1 and "A" <= ch <= "Z" and ch not in seen:
                result.append(ch)
                seen.add(ch)
        return result if len(result) >= 2 else None

    def _on_upload(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择空白模板图片", "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp)",
        )
        if not path:
            return
        self.template_image_path = path
        self.upload_status.setText(os.path.basename(path))
        self.detected_config = None
        self.preview_image = None
        self.template_img = None
        self.selected_roi = None
        self.roi_selection_label.setText("当前选中：无")
        self._update_option_combo([])
        self.btn_save.setEnabled(False)

    def _on_detect(self):
        if not self.template_image_path:
            QMessageBox.warning(self, "提示", "请先上传空白模板图片")
            return

        valid_opts = self._get_valid_options()
        if not valid_opts:
            QMessageBox.warning(self, "提示", "请选择或输入有效的选项集合")
            return

        q_count = self.spin_question_count.value()
        layout_mode = self.combo_layout.currentText()
        shape_map = {"圆圈": "circle", "方框": "square"}
        option_shape = shape_map.get(self.combo_shape.currentText(), "circle")

        self.btn_detect.setEnabled(False)
        self.btn_detect.setText("正在检测...")
        QApplication.processEvents()

        try:
            config, preview, err = self.calibrator.generate_config(
                self.template_image_path, q_count, valid_opts, layout_mode,
                option_shape=option_shape,
            )
        except Exception as e:
            config, preview, err = None, None, str(e)

        self.btn_detect.setEnabled(True)
        self.btn_detect.setText("自动检测选项区域")

        if config is None:
            self.detected_config = None
            self.preview_image = None
            self.template_img = None
            self.selected_roi = None
            self.roi_selection_label.setText("当前选中：无")
            self.btn_save.setEnabled(False)
            self.detect_status.setText(f"检测失败: {err}")
            self.preview_label.setText("检测失败")
            QMessageBox.warning(self, "检测失败", err)
            return

        self.detected_config = config
        # 注入 profile_name + question_types
        name = self.input_name.text().strip()
        if name:
            self.detected_config["profile_name"] = name
        self.detected_config["question_types"] = self._build_question_types(q_count)

        # 如果是自动识别，更新 UI 中的排列方式显示
        detected = config.get("layout_mode", "")
        layout_map = {
            "single_column": "单列纵向",
            "double_column": "双列纵向",
            "triple_column": "三列纵向",
        }
        if detected and self.combo_layout.currentText() == "自动识别":
            display = layout_map.get(detected, detected)
            if display in ["单列纵向", "双列纵向", "三列纵向"]:
                idx = self.combo_layout.findText(display)
                if idx >= 0:
                    self.combo_layout.setCurrentIndex(idx)

        # 保存模板原图供编辑使用
        self.template_img = img = self.calibrator.load_image(
            self.template_image_path
        )

        # 初始化编辑控件：选项下拉框、选中状态
        self._update_option_combo(valid_opts)
        self.selected_roi = None
        self.roi_selection_label.setText("当前选中：无（点击预览图选中选项框）")
        self.btn_save.setEnabled(True)

        total = q_count * len(valid_opts)
        detected = sum(len(q["options"]) for q in config.get("questions", []))
        self.detect_status.setText(
            f"检测成功！共 {q_count} 题，已检测 {detected} 个选项框。"
            " 点击预览图可选中编辑。"
        )

        self.preview_image = preview
        self._refresh_editor_preview()

    def _on_save(self):
        if self.detected_config is None:
            QMessageBox.warning(self, "提示", "请先成功检测后再保存")
            return

        name = self.input_name.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "请输入模板名称")
            return

        # --- 校验完整性 ---
        option_labels = self.detected_config.get("option_labels", [])
        q_count = self.detected_config.get("question_count", 0)
        option_set = set(option_labels)
        missing = []
        total_rois = 0
        for q_id in range(1, q_count + 1):
            found = False
            for q in self.detected_config.get("questions", []):
                if q["id"] == q_id:
                    found = True
                    q_options = q.get("options", {})
                    if len(q_options) < 2:
                        missing.append(f"  第 {q_id} 题 选项数量少于 2 个")
                    # 校验 ROI 有效性
                    for opt, roi in q_options.items():
                        if option_set and opt not in option_set:
                            missing.append(f"  第 {q_id} 题 {opt} 不在选项全集中")
                        if not (roi.get("w", 0) > 0 and roi.get("h", 0) > 0):
                            missing.append(f"  第 {q_id} 题 {opt} ROI 尺寸无效")
                    total_rois += len(q_options)
                    break
            if not found:
                missing.append(f"  第 {q_id} 题 缺少选项坐标")

        if missing:
            QMessageBox.warning(
                self, "校验失败",
                f"模板配置不完整，共 {len(missing)} 处缺失:\n"
                + "\n".join(missing[:15])
                + ("\n  ..." if len(missing) > 15 else "")
                + "\n\n请使用编辑工具补全所有选项框后再保存。"
            )
            return

        reply = QMessageBox.question(
            self, "确认保存",
            f"共 {q_count} 题，检测到 {total_rois} 个 ROI。\n"
            f"选项全集：{'、'.join(option_labels)}。\n\n"
            "确认无误后点击「是」保存配置。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        # 写入 profile_name
        self.detected_config["profile_name"] = name

        # 生成 profile_id
        ts = time.strftime("%Y%m%d_%H%M%S")
        safe_name = name.replace(" ", "_").replace("/", "_").replace("\\", "_")
        profile_id = f"{safe_name}_{ts}"

        try:
            profile_dir = get_template_profile_dir(profile_id)
            os.makedirs(profile_dir, exist_ok=True)

            # 保存 JSON
            import json
            config_path = get_template_profile_config_path(profile_id)
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(self.detected_config, f, ensure_ascii=False, indent=2)

            # 复制模板图片
            img_path = get_template_profile_image_path(profile_id)
            safe_copy_image(self.template_image_path, img_path)
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"无法保存配置: {str(e)}")
            return

        self._saved_profile_id = profile_id
        QMessageBox.information(self, "保存成功", f"模板配置「{name}」已保存。")
        self.accept()

    def get_saved_profile_id(self) -> str:
        return getattr(self, "_saved_profile_id", "")

    def _show_preview(self, img: np.ndarray):
        if img is None:
            return
        h, w = img.shape[:2]
        lw = self.preview_label.width()
        lh = self.preview_label.height()
        if lw < 10 or lh < 10:
            lw, lh = 400, 300
        scale = min(lw / w, lh / h)
        resized = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        q_img = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                       rgb.shape[1] * 3, QImage.Format_RGB888)
        self.preview_label.setPixmap(QPixmap.fromImage(q_img))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.template_img is not None and self.detected_config is not None:
            # 有编辑上下文 → 重绘带 ROI 框的预览
            h, w = self.template_img.shape[:2]
            lw = self.preview_label.width()
            lh = self.preview_label.height()
            if lw < 10 or lh < 10:
                lw, lh = 400, 300
            img = self.template_img.copy()
            for q in self.detected_config.get("questions", []):
                for opt_label, roi in q["options"].items():
                    x, y, rw_roi, rh_roi = roi["x"], roi["y"], roi["w"], roi["h"]
                    is_sel = (self.selected_roi == (q["id"], opt_label))
                    color = (0, 0, 255) if is_sel else (0, 200, 0)
                    thick = 3 if is_sel else 1
                    cv2.rectangle(img, (x, y), (x + rw_roi, y + rh_roi), color, thick)
                    label = f"{q['id']}{opt_label}"
                    tx, ty = x + rw_roi + 2, y + rh_roi // 2 + 5
                    (tw2, th2), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
                    cv2.rectangle(img, (tx - 1, ty - th2 - 2),
                                  (tx + tw2 + 2, ty + 2), color, -1)
                    cv2.putText(img, label, (tx, ty),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                (255, 255, 255), 1)
            self._show_preview(img)
        elif self.preview_image is not None:
            self._show_preview(self.preview_image)


# ==================== 主窗口 ====================

class MainWindow(QWidget):

    COL_INDEX = 0;    COL_FILENAME = 1;   COL_STATUS = 2
    COL_SCORE = 3;    COL_CORRECT = 4;    COL_TOTAL = 5
    COL_WRONG = 6;    COL_REVIEW = 7;     COL_ERROR = 8

    PRESET_OPTIONS = {
        "A-D 四选项": ["A", "B", "C", "D"],
        "A-E 五选项": ["A", "B", "C", "D", "E"],
        "A-F 六选项": ["A", "B", "C", "D", "E", "F"],
    }

    def __init__(self):
        super().__init__()
        self.settings = load_settings()

        # ---- 模板配置 Profile ----
        self.current_profile_id: str = self.settings.get(
            "current_template_profile_id", ""
        )
        self.current_profile_config_path: str = ""
        self._profile_loaded: bool = False

        # ---- 动态选项 ----
        self.valid_options: List[str] = list(
            self.settings.get("valid_options", ["A", "B", "C", "D"])
        )
        self.template_options_valid: bool = False

        # ---- 状态变量 ----
        self.standard_answers: Optional[dict] = None
        self._current_template_path: str = ""
        self._template_available: bool = False
        self.student_image_path: str = ""
        self.batch_student_image_paths: List[str] = []
        self.batch_results: List[dict] = []
        self._answer_card_path: str = ""
        self.detect_result: Optional[dict] = None
        self.grade_result: Optional[dict] = None
        self.current_theme = "light"
        self._display_image: Optional[np.ndarray] = None

        # ---- 初始化 OMRGrader ----
        default_config = resource_path(os.path.join("config", "template_config.json"))
        self.grader = OMRGrader(default_config)

        # ---- UI ----
        self._init_ui()
        self._apply_theme()
        QTimer.singleShot(100, self._on_startup)

    # ==================== 启动逻辑 ====================

    def _on_startup(self):
        # 先刷新 profile 列表
        self._refresh_profile_combo()

        # 尝试加载已保存的 profile
        pid = self.settings.get("current_template_profile_id", "")
        if pid:
            profiles = list_template_profiles()
            matching = [p for p in profiles if p["id"] == pid]
            if matching:
                self._load_profile(pid)
                self._update_answer_card_status()
                return

        # 回退到内置默认配置
        self._load_fallback_template()

        # 恢复标准答案卡状态（含识别按钮启用/禁用）
        self._update_answer_card_status()

    def _load_fallback_template(self):
        """回退加载内置默认 config/template_config.txt。"""
        builtin = get_builtin_template_path()
        deleted = self.settings.get("template_user_deleted", False)

        if not deleted and os.path.exists(builtin):
            self._load_template_from_path(builtin)
            self._template_available = True
            self._update_template_status()
        else:
            self._current_template_path = ""
            self._template_available = False
            self._show_text("未设置标准模板，请上传或选择模板配置")
            self.image_hint.setText("")
            self._update_template_status()

        self._validate_template_options()
        self._update_grade_button()

    # ==================== UI 构建 ====================

    def _init_ui(self):
        self.setWindowTitle("答题卡自动阅卷系统 v1.2")
        self.setMinimumSize(900, 600)
        self.resize(1200, 800)

        splitter = QSplitter(Qt.Horizontal)

        # 左侧预览
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(8, 8, 8, 8)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(400, 500)
        self.image_label.setStyleSheet(
            "border: 1px dashed #AAA; border-radius: 8px;")
        self.image_label.setText("正在加载...")
        left_layout.addWidget(self.image_label)

        self.image_hint = QLabel("")
        self.image_hint.setAlignment(Qt.AlignCenter)
        self.image_hint.setObjectName("infoLabel")
        left_layout.addWidget(self.image_hint)

        splitter.addWidget(left_panel)

        # 右侧滚动区
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(8)

        # 1. 模板配置管理（新增）
        self._build_profile_section(right_layout)

        # 2. 标准模板管理（保留原图片上传/删除）
        self._build_template_section(right_layout)

        # 3. 试卷选项设置
        self._build_option_section(right_layout)

        # 4. 标准答案
        self._build_answer_section(right_layout)

        # 5. 学生答题卡
        self._build_student_section(right_layout)

        # 6. 标准答案卡
        self._build_answer_card_section(right_layout)

        # 7. 阅卷操作
        self._build_action_section(right_layout)

        # 8. 阅卷结果
        self._build_result_section(right_layout)

        # 9. 批量阅卷
        self._build_batch_section(right_layout)

        right_layout.addStretch()
        scroll.setWidget(right_panel)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(splitter)

    # ----- 1. 模板配置管理（新增） -----
    def _build_profile_section(self, layout: QVBoxLayout):
        group = QGroupBox("模板配置管理")
        g_layout = QVBoxLayout(group)

        self.profile_status_label = QLabel("当前模板配置：未选择")
        self.profile_status_label.setObjectName("infoLabel")
        self.profile_status_label.setWordWrap(True)
        g_layout.addWidget(self.profile_status_label)

        combo_row = QHBoxLayout()
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumWidth(200)
        combo_row.addWidget(self.profile_combo, stretch=1)

        self.btn_refresh_profiles = QPushButton("刷新列表")
        self.btn_refresh_profiles.setObjectName("secondaryBtn")
        self.btn_refresh_profiles.clicked.connect(self._on_refresh_profiles)
        combo_row.addWidget(self.btn_refresh_profiles)

        g_layout.addLayout(combo_row)

        btn_row = QHBoxLayout()

        self.btn_use_profile = QPushButton("使用选中配置")
        self.btn_use_profile.setObjectName("primaryBtn")
        self.btn_use_profile.clicked.connect(self._on_use_profile)
        btn_row.addWidget(self.btn_use_profile)

        self.btn_new_profile = QPushButton("新建模板配置")
        self.btn_new_profile.setObjectName("successBtn")
        self.btn_new_profile.clicked.connect(self._on_new_profile)
        btn_row.addWidget(self.btn_new_profile)

        self.btn_delete_profile = QPushButton("删除选中配置")
        self.btn_delete_profile.setObjectName("dangerBtn")
        self.btn_delete_profile.clicked.connect(self._on_delete_profile)
        btn_row.addWidget(self.btn_delete_profile)

        g_layout.addLayout(btn_row)
        layout.addWidget(group)

    # ----- 2. 标准模板管理（保留） -----
    def _build_template_section(self, layout: QVBoxLayout):
        group = QGroupBox("标准模板管理（独立上传）")
        g_layout = QVBoxLayout(group)

        self.template_status_label = QLabel("当前模板：正在加载...")
        self.template_status_label.setObjectName("infoLabel")
        self.template_status_label.setWordWrap(True)
        g_layout.addWidget(self.template_status_label)

        btn_row = QHBoxLayout()
        self.btn_upload_template = QPushButton("上传/更换标准模板")
        self.btn_upload_template.setObjectName("primaryBtn")
        self.btn_upload_template.clicked.connect(self._on_upload_template)
        btn_row.addWidget(self.btn_upload_template)

        self.btn_delete_template = QPushButton("删除标准模板")
        self.btn_delete_template.setObjectName("dangerBtn")
        self.btn_delete_template.clicked.connect(self._on_delete_template)
        btn_row.addWidget(self.btn_delete_template)

        g_layout.addLayout(btn_row)
        layout.addWidget(group)

    # ----- 3. 试卷选项设置 -----
    def _build_option_section(self, layout: QVBoxLayout):
        group = QGroupBox("试卷选项设置")
        g_layout = QVBoxLayout(group)

        self.option_status_label = QLabel("当前选项：--")
        self.option_status_label.setObjectName("infoLabel")
        self.option_status_label.setWordWrap(True)
        g_layout.addWidget(self.option_status_label)

        combo_row = QHBoxLayout()
        self.option_combo = QComboBox()
        self.option_combo.addItems(list(self.PRESET_OPTIONS.keys()) + ["自定义"])
        self.option_combo.currentTextChanged.connect(self._on_option_combo_changed)
        combo_row.addWidget(self.option_combo)

        self.custom_option_input = QLineEdit()
        self.custom_option_input.setPlaceholderText("如: ABCDE 或 A,B,C,D,E")
        self.custom_option_input.setMaxLength(20)
        self.custom_option_input.setVisible(False)
        combo_row.addWidget(self.custom_option_input)

        g_layout.addLayout(combo_row)

        self.btn_apply_options = QPushButton("应用选项设置")
        self.btn_apply_options.setObjectName("primaryBtn")
        self.btn_apply_options.clicked.connect(self._on_apply_options)
        g_layout.addWidget(self.btn_apply_options)

        self.option_validate_label = QLabel("")
        self.option_validate_label.setObjectName("warnLabel")
        self.option_validate_label.setWordWrap(True)
        g_layout.addWidget(self.option_validate_label)

        layout.addWidget(group)

    # ----- 4-9: 保留原有构建方法（略，在后续完整代码中）-----
    # (实际文件中包含完整代码，此处用简洁方式)

    def _build_answer_section(self, layout):
        group = QGroupBox("标准答案"); gl = QVBoxLayout(group)
        self.answer_input = QLineEdit()
        self.answer_input.setPlaceholderText("请输入标准答案，如: ACDBABCD")
        self.answer_input.setMaxLength(100); gl.addWidget(self.answer_input)
        br = QHBoxLayout()
        self.btn_use_answer = QPushButton("使用标准答案")
        self.btn_use_answer.setObjectName("primaryBtn")
        self.btn_use_answer.clicked.connect(self._on_use_answer); br.addWidget(self.btn_use_answer)
        self.btn_clear_answer = QPushButton("清除标准答案")
        self.btn_clear_answer.setObjectName("secondaryBtn")
        self.btn_clear_answer.clicked.connect(self._on_clear_answer); br.addWidget(self.btn_clear_answer)
        gl.addLayout(br)
        self.answer_parsed_label = QLabel("已解析答案: --")
        self.answer_parsed_label.setObjectName("infoLabel")
        self.answer_parsed_label.setWordWrap(True); gl.addWidget(self.answer_parsed_label)
        layout.addWidget(group)

    def _build_student_section(self, layout):
        group = QGroupBox("学生答题卡"); gl = QVBoxLayout(group)
        self.student_status_label = QLabel("当前学生答题卡：未选择")
        self.student_status_label.setObjectName("infoLabel")
        self.student_status_label.setWordWrap(True); gl.addWidget(self.student_status_label)
        br = QHBoxLayout()
        self.btn_upload_student = QPushButton("上传学生答题卡")
        self.btn_upload_student.setObjectName("uploadBtn")
        self.btn_upload_student.clicked.connect(self._on_upload_student); br.addWidget(self.btn_upload_student)
        self.btn_clear_student = QPushButton("清除学生答题卡")
        self.btn_clear_student.setObjectName("secondaryBtn")
        self.btn_clear_student.clicked.connect(self._on_clear_student); br.addWidget(self.btn_clear_student)
        gl.addLayout(br); layout.addWidget(group)

    def _build_answer_card_section(self, layout):
        group = QGroupBox("标准答案卡识别"); gl = QVBoxLayout(group)
        self.answer_card_status_label = QLabel("当前标准答案卡：未上传")
        self.answer_card_status_label.setObjectName("infoLabel")
        self.answer_card_status_label.setWordWrap(True); gl.addWidget(self.answer_card_status_label)
        br = QHBoxLayout()
        self.btn_upload_answer_card = QPushButton("上传标准答案卡")
        self.btn_upload_answer_card.setObjectName("uploadBtn")
        self.btn_upload_answer_card.clicked.connect(self._on_upload_answer_card); br.addWidget(self.btn_upload_answer_card)
        self.btn_delete_answer_card = QPushButton("删除标准答案卡")
        self.btn_delete_answer_card.setObjectName("dangerBtn")
        self.btn_delete_answer_card.clicked.connect(self._on_delete_answer_card); br.addWidget(self.btn_delete_answer_card)
        gl.addLayout(br)
        br2 = QHBoxLayout()
        self.btn_recognize_answer_card = QPushButton("识别标准答案卡")
        self.btn_recognize_answer_card.setObjectName("primaryBtn")
        self.btn_recognize_answer_card.clicked.connect(self._on_recognize_answer_card)
        self.btn_recognize_answer_card.setEnabled(False); br2.addWidget(self.btn_recognize_answer_card)
        br2.addStretch(); gl.addLayout(br2)
        self.answer_card_recog_status = QLabel("")
        self.answer_card_recog_status.setObjectName("infoLabel")
        self.answer_card_recog_status.setWordWrap(True); gl.addWidget(self.answer_card_recog_status)
        layout.addWidget(group)

    def _build_action_section(self, layout):
        group = QGroupBox("阅卷操作"); gl = QVBoxLayout(group)
        self.btn_grade = QPushButton("开始阅卷")
        self.btn_grade.setObjectName("successBtn")
        self.btn_grade.clicked.connect(self._on_start_grade)
        self.btn_grade.setEnabled(False); gl.addWidget(self.btn_grade)
        self.btn_theme = QPushButton("切换深色主题")
        self.btn_theme.setObjectName("themeBtn")
        self.btn_theme.clicked.connect(self._on_toggle_theme); gl.addWidget(self.btn_theme)
        layout.addWidget(group)

    def _build_result_section(self, layout):
        group = QGroupBox("阅卷结果"); gl = QVBoxLayout(group)
        self.score_label = QLabel("得分: -- 分")
        self.score_label.setObjectName("scoreLabel")
        self.score_label.setAlignment(Qt.AlignCenter); gl.addWidget(self.score_label)
        self.correct_label = QLabel("正确题数: -- / --")
        self.correct_label.setObjectName("infoLabel"); gl.addWidget(self.correct_label)
        self.wrong_label = QLabel("错题: --")
        self.wrong_label.setObjectName("warnLabel"); self.wrong_label.setWordWrap(True); gl.addWidget(self.wrong_label)
        self.review_label = QLabel("需复核: --")
        self.review_label.setObjectName("infoLabel"); self.review_label.setWordWrap(True); gl.addWidget(self.review_label)
        layout.addWidget(group)

    def _build_batch_section(self, layout):
        group = QGroupBox("批量阅卷"); gl = QVBoxLayout(group)
        self.batch_status_label = QLabel("批量列表：未选择")
        self.batch_status_label.setObjectName("infoLabel")
        self.batch_status_label.setWordWrap(True); gl.addWidget(self.batch_status_label)
        br = QHBoxLayout()
        self.btn_select_batch = QPushButton("批量选择学生答题卡")
        self.btn_select_batch.setObjectName("uploadBtn")
        self.btn_select_batch.clicked.connect(self._on_select_batch_students); br.addWidget(self.btn_select_batch)
        self.btn_clear_batch = QPushButton("清空批量列表")
        self.btn_clear_batch.setObjectName("secondaryBtn")
        self.btn_clear_batch.clicked.connect(self._on_clear_batch_students); br.addWidget(self.btn_clear_batch)
        self.btn_start_batch = QPushButton("开始批量阅卷")
        self.btn_start_batch.setObjectName("batchBtn")
        self.btn_start_batch.clicked.connect(self._on_start_batch_grade)
        self.btn_start_batch.setEnabled(False); br.addWidget(self.btn_start_batch)
        gl.addLayout(br)

        # 导出按钮行
        export_btn_row = QHBoxLayout()
        self.btn_export_excel = QPushButton("导出 Excel")
        self.btn_export_excel.setObjectName("exportBtn")
        self.btn_export_excel.clicked.connect(self._on_export_excel)
        self.btn_export_excel.setEnabled(False)
        export_btn_row.addWidget(self.btn_export_excel)

        self.btn_export_csv = QPushButton("导出 CSV")
        self.btn_export_csv.setObjectName("exportBtn")
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        self.btn_export_csv.setEnabled(False)
        export_btn_row.addWidget(self.btn_export_csv)

        export_btn_row.addStretch()
        gl.addLayout(export_btn_row)

        self.batch_table = QTableWidget()
        self.batch_table.setColumnCount(9)
        self.batch_table.setHorizontalHeaderLabels([
            "序号","文件名","识别状态","得分","正确题数","总题数","错题","需复核","错误信息"])
        self.batch_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.batch_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.batch_table.setMinimumHeight(200); self.batch_table.setVisible(False)
        hdr = self.batch_table.horizontalHeader()
        hdr.setSectionResizeMode(self.COL_INDEX, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_FILENAME, QHeaderView.Stretch)
        hdr.setSectionResizeMode(self.COL_STATUS, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_SCORE, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_CORRECT, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_TOTAL, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_WRONG, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_REVIEW, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_ERROR, QHeaderView.Stretch)
        gl.addWidget(self.batch_table); layout.addWidget(group)

    # ==================== 主题 ====================
    def _apply_theme(self):
        ss = LIGHT_THEME if self.current_theme == "light" else DARK_THEME
        self.setStyleSheet(ss)
        self.btn_theme.setText("切换深色主题" if self.current_theme == "light" else "切换浅色主题")

    def _on_toggle_theme(self):
        self.current_theme = "dark" if self.current_theme == "light" else "light"
        self._apply_theme()

    # ==================== 图片显示 ====================
    def _show_image(self, img):
        if img is None: return
        self._display_image = img
        h, w = img.shape[:2]
        lw, lh = self.image_label.width(), self.image_label.height()
        if lw < 10 or lh < 10: return
        s = min(lw / w, lh / h)
        nw, nh = int(w * s), int(h * s)
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        if len(r.shape) == 2:
            qi = QImage(r.data, nw, nh, nw, QImage.Format_Grayscale8)
        else:
            rgb = cv2.cvtColor(r, cv2.COLOR_BGR2RGB)
            qi = QImage(rgb.data, nw, nh, nw * 3, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qi))

    def _show_text(self, text):
        self._display_image = None
        self.image_label.setPixmap(QPixmap())
        self.image_label.setText(text)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._display_image is not None:
            self._show_image(self._display_image)

    # ==================== Profile 管理方法 ====================

    def _refresh_profile_combo(self):
        self.profile_combo.clear()
        profiles = list_template_profiles()
        for p in profiles:
            self.profile_combo.addItem(f"{p['name']} ({p['id'][:20]}...)", p["id"])
        # 选中当前 profile
        if self.current_profile_id:
            for i in range(self.profile_combo.count()):
                if self.profile_combo.itemData(i) == self.current_profile_id:
                    self.profile_combo.setCurrentIndex(i)
                    break
        self._update_profile_status()

    def _update_profile_status(self):
        pid = self.current_profile_id
        if pid:
            profiles = list_template_profiles()
            match = next((p for p in profiles if p["id"] == pid), None)
            if match:
                self.profile_status_label.setText(
                    f"当前模板配置：{match['name']}")
                return
        self.profile_status_label.setText("当前模板配置：未选择（使用默认演示配置）")

    def _on_refresh_profiles(self):
        self._refresh_profile_combo()
        QMessageBox.information(self, "已刷新", "模板配置列表已刷新")

    def _on_use_profile(self):
        idx = self.profile_combo.currentIndex()
        if idx < 0:
            QMessageBox.warning(self, "提示", "请先选择一个模板配置")
            return
        pid = self.profile_combo.itemData(idx)
        if not pid:
            return
        self._load_profile(pid)
        QMessageBox.information(
            self, "已切换",
            f"已切换到模板配置。\n标准答案已清空，请重新输入。")

    def _load_profile(self, profile_id: str):
        config_path = get_template_profile_config_path(profile_id)
        img_path = get_template_profile_image_path(profile_id)

        if not os.path.exists(config_path):
            QMessageBox.warning(self, "错误", f"模板配置文件不存在: {config_path}")
            return

        # 直接读取配置获取 option_labels（不通过 reload_config 篡改 grader）
        try:
            import json
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception as e:
            QMessageBox.warning(self, "加载失败", f"无法加载模板配置: {str(e)}")
            return

        option_labels = cfg.get("option_labels", ["A", "B", "C", "D"])
        self.valid_options = list(option_labels)

        # 加载模板图片预览
        if os.path.exists(img_path):
            self._load_template_from_path(img_path)
            self._template_available = True
        else:
            self._template_available = True  # 有 config 就算可用

        self.current_profile_id = profile_id
        self.current_profile_config_path = config_path
        self._profile_loaded = True

        # 用 profile 配置重建 grader（不做 rescale，只加载配置）
        try:
            self.grader = OMRGrader(config_path)
        except Exception:
            pass  # 保持旧 grader，阅卷时会重建

        # 持久化
        self.settings["current_template_profile_id"] = profile_id
        self.settings["valid_options"] = list(self.valid_options)
        save_settings(self.settings)

        # 清空旧状态
        self._on_clear_answer()
        self.grade_result = None
        self.detect_result = None
        self._display_results()
        self._clear_batch_table()

        # 更新 UI
        self._update_profile_status()
        self._update_template_status()
        self._sync_option_ui_from_valid_options()
        self._validate_template_options()
        self._update_grade_button()

    def _on_new_profile(self):
        dlg = TemplateCalibrationDialog(self)
        if dlg.exec_() == QDialog.Accepted:
            pid = dlg.get_saved_profile_id()
            if pid:
                self._refresh_profile_combo()
                # 选中新配置
                for i in range(self.profile_combo.count()):
                    if self.profile_combo.itemData(i) == pid:
                        self.profile_combo.setCurrentIndex(i)
                        break
                self._load_profile(pid)

    def _on_delete_profile(self):
        idx = self.profile_combo.currentIndex()
        if idx < 0:
            QMessageBox.warning(self, "提示", "请先选择一个模板配置")
            return
        pid = self.profile_combo.itemData(idx)
        if not pid:
            return
        pname = self.profile_combo.currentText()
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除模板配置「{pname}」吗？\n\n此操作不可恢复。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes:
            return

        delete_template_profile(pid)

        if self.current_profile_id == pid:
            self.current_profile_id = ""
            self.current_profile_config_path = ""
            self._profile_loaded = False
            self.settings["current_template_profile_id"] = ""
            save_settings(self.settings)
            self._load_fallback_template()
            self._on_clear_answer()
            self._clear_batch_table()

        self._refresh_profile_combo()
        self._update_profile_status()

    # ==================== 标准模板管理（独立上传/删除，保留原逻辑）====================
    def _load_template_by_settings(self):
        # 此方法已被 _on_startup 替代，保留兼容
        self._on_startup()

    def _load_template_from_path(self, path):
        try:
            img = OMRGrader.load_image(path)
            self._current_template_path = path
            self._display_image = img
            fname = os.path.basename(path)
            self.image_hint.setText(f"模板: {fname}")
            self._show_image(img)
        except Exception:
            self._current_template_path = ""
            self._show_text("模板图片加载失败")
            self.image_hint.setText("")

    def _update_template_status(self):
        if self._current_template_path and os.path.exists(self._current_template_path):
            fname = os.path.basename(self._current_template_path)
            self.template_status_label.setText(f"当前模板：已加载 {fname}")
        else:
            self.template_status_label.setText("当前模板：未设置")

    def _on_upload_template(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择标准答题卡模板图片", "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp)")
        if not file_path: return
        dst = get_user_template_path()
        try:
            safe_copy_image(file_path, dst)
        except Exception as e:
            QMessageBox.critical(self, "复制失败", f"无法保存模板图片:\n{str(e)}"); return
        # self._adapt_template_size(dst)  # 禁用自动缩放，避免破坏 ROI 坐标
        self.settings["template_image_path"] = dst
        self.settings["template_user_deleted"] = False
        save_settings(self.settings)
        self._load_template_from_path(dst)
        self._template_available = True
        self._update_template_status()
        self._validate_template_options()
        self._update_grade_button()

    def _on_delete_template(self):
        reply = QMessageBox.question(
            self, "确认删除",
            "确定要删除当前标准模板吗？\n\n删除后需要重新上传模板才能进行阅卷。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes: return
        safe_delete_file(get_user_template_path())
        self.settings["template_image_path"] = ""
        self.settings["template_user_deleted"] = True
        save_settings(self.settings)
        self._current_template_path = ""
        self._template_available = False
        self._show_text("未设置标准模板，请上传")
        self.image_hint.setText("")
        self._update_template_status()
        self._update_grade_button()

    def _adapt_template_size(self, image_path):
        # 暂时禁用自动缩放，避免篡改 grader 内部 ROI 坐标
        return

    # ==================== 选项设置（保留原逻辑）====================
    def _sync_option_ui_from_valid_options(self):
        matched = False
        for label, opts in self.PRESET_OPTIONS.items():
            if self.valid_options == opts:
                self.option_combo.setCurrentText(label)
                self.custom_option_input.setVisible(False)
                matched = True; break
        if not matched:
            self.option_combo.setCurrentText("自定义")
            self.custom_option_input.setText("".join(self.valid_options))
            self.custom_option_input.setVisible(True)
        self._update_option_status_label()

    def _on_option_combo_changed(self, text):
        self.custom_option_input.setVisible(text == "自定义")

    def _on_apply_options(self):
        combo_text = self.option_combo.currentText()
        if combo_text in self.PRESET_OPTIONS:
            new_options = list(self.PRESET_OPTIONS[combo_text])
        else:
            raw = self.custom_option_input.text().strip()
            if not raw:
                QMessageBox.warning(self, "提示", "请输入自定义选项"); return
            new_options = self._parse_custom_options(raw)
            if new_options is None: return

        self.valid_options = new_options
        self.settings["valid_options"] = list(self.valid_options)
        save_settings(self.settings)
        self._on_clear_answer()
        self._update_option_status_label()
        self._validate_template_options()
        self._update_grade_button()

        allowed = "、".join(self.valid_options)
        QMessageBox.information(
            self, "选项已更新",
            f"当前试卷允许选项：{allowed}\n\n标准答案已清空，请重新输入。")

    def _parse_custom_options(self, raw):
        s = raw.strip().upper()
        if "," in s: parts = [p.strip() for p in s.split(",") if p.strip()]
        elif " " in s: parts = [p.strip() for p in s.split(" ") if p.strip()]
        else: parts = list(s)
        seen, result = set(), []
        for ch in parts:
            if len(ch) != 1 or not ("A" <= ch <= "Z"):
                QMessageBox.warning(self, "格式错误", f"非法选项: '{ch}'。每个选项必须是单个大写字母 A-Z。"); return None
            if ch not in seen:
                result.append(ch); seen.add(ch)
        if len(result) < 2:
            QMessageBox.warning(self, "提示", "选项数量不能少于 2 个"); return None
        if len(result) > 8:
            QMessageBox.warning(self, "提示", "选项数量不能超过 8 个"); return None
        return result

    def _update_option_status_label(self):
        self.option_status_label.setText(f"当前选项：{'、'.join(self.valid_options)}")

    def _validate_template_options(self):
        if not self._template_available:
            self.template_options_valid = False
            self.option_validate_label.setText("")
            return

        missing_map = {}
        invalid_map = {}
        valid_set = set(self.valid_options)
        for q_cfg in self.grader.questions:
            q_id = q_cfg["id"]
            cfg_opts = set(q_cfg["options"].keys())
            if len(cfg_opts) < 2:
                missing_map[q_id] = ["至少2个选项"]
            invalid = sorted(o for o in cfg_opts if o not in valid_set)
            if invalid:
                invalid_map[q_id] = invalid

        if missing_map or invalid_map:
            self.template_options_valid = False
            lines = ["当前模板配置与选项设置不匹配。",
                      f"当前选项设置：{'、'.join(self.valid_options)}",
                      "以下题目需要检查："]
            for q_id, missed in missing_map.items():
                lines.append(f"  第 {q_id} 题：{'、'.join(missed)}")
            for q_id, invalid in invalid_map.items():
                lines.append(f"  第 {q_id} 题存在非法选项：{'、'.join(invalid)}")
            lines.append("请更换模板，或调整选项设置。")
            self.option_validate_label.setText("\n".join(lines))
        else:
            self.template_options_valid = True
            self.option_validate_label.setText("")

    # ==================== 标准答案 ====================
    def _on_use_answer(self):
        text = self.answer_input.text().strip()
        if not text:
            QMessageBox.warning(self, "提示", "请先输入标准答案"); return
        try:
            self.standard_answers = parse_answer(text, self.valid_options)
        except ValueError as e:
            QMessageBox.warning(self, "答案格式错误", str(e)); return
        invalid = []
        question_options = {
            q["id"]: set(q.get("options", {}).keys())
            for q in getattr(self.grader, "questions", [])
        }
        for q_id, ans in self.standard_answers.items():
            valid = question_options.get(q_id)
            if valid and not set(str(ans)).issubset(valid):
                invalid.append(f"第 {q_id} 题不包含选项 {''.join(sorted(set(str(ans)) - valid))}")
        if invalid:
            QMessageBox.warning(
                self, "答案与模板不匹配",
                "\n".join(invalid[:12])
                + ("\n..." if len(invalid) > 12 else "")
            )
            self.standard_answers = None
            return
        total = len(self.standard_answers)
        answers_str = " ".join(f"{q}:{a}" for q, a in self.standard_answers.items())
        self.answer_parsed_label.setText(f"已解析答案 ({total}题): {answers_str}")
        self._update_grade_button()

    def _on_clear_answer(self):
        self.answer_input.clear()
        self.standard_answers = None
        self.answer_parsed_label.setText("已解析答案: --")
        self._update_grade_button()

    # ==================== 学生答题卡 ====================
    def _on_upload_student(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择学生答题卡图片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp)")
        if not file_path: return
        self.student_image_path = file_path
        self._update_student_status()
        try:
            img = OMRGrader.load_image(file_path)
            self._display_image = img
            self.image_hint.setText(f"学生答题卡: {os.path.basename(file_path)}")
            self._show_image(img)
        except Exception as e:
            QMessageBox.warning(self, "加载失败", f"无法加载学生答题卡:\n{str(e)}"); return
        self._update_grade_button()

    def _on_clear_student(self):
        self.student_image_path = ""
        self._update_student_status()
        if self._current_template_path and os.path.exists(self._current_template_path):
            try:
                img = OMRGrader.load_image(self._current_template_path)
                self._display_image = img
                self.image_hint.setText(f"模板: {os.path.basename(self._current_template_path)}")
                self._show_image(img)
            except Exception:
                self._show_text("未设置标准模板，请上传"); self.image_hint.setText("")
        else:
            self._show_text("未设置标准模板，请上传"); self.image_hint.setText("")
        self._update_grade_button()

    def _update_student_status(self):
        if self.student_image_path:
            fname = os.path.basename(self.student_image_path)
            self.student_status_label.setText(f"当前学生答题卡：{fname}")
        else:
            self.student_status_label.setText("当前学生答题卡：未选择")

    # ==================== 标准答案卡 ====================
    def _on_upload_answer_card(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择标准答案卡图片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp)")
        if not file_path: return
        dst = get_user_answer_card_path()
        try: safe_copy_image(file_path, dst)
        except Exception as e:
            QMessageBox.critical(self, "复制失败", f"无法保存标准答案卡:\n{str(e)}"); return
        self.settings["answer_card_image_path"] = dst
        save_settings(self.settings)
        self._answer_card_path = dst
        self._update_answer_card_status()
        self.btn_recognize_answer_card.setEnabled(True)
        self.answer_card_recog_status.setText("已上传，可点击「识别标准答案卡」自动生成标准答案")
        QMessageBox.information(self, "已保存",
            "标准答案卡已保存。\n\n请点击「识别标准答案卡」自动生成标准答案，"
            "或继续手动输入。")

    def _on_delete_answer_card(self):
        reply = QMessageBox.question(self, "确认删除",
            "确定要删除当前标准答案卡吗？\n\n此操作不会影响手动输入的标准答案和模板图片。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes: return
        safe_delete_file(get_user_answer_card_path())
        self.settings["answer_card_image_path"] = ""
        save_settings(self.settings)
        self._answer_card_path = ""
        self._update_answer_card_status()
        self.btn_recognize_answer_card.setEnabled(False)
        self.answer_card_recog_status.setText("")

    def _update_answer_card_status(self):
        path = self.settings.get("answer_card_image_path", "")
        if path and os.path.exists(path):
            self.answer_card_status_label.setText(f"当前标准答案卡：{os.path.basename(path)}")
            self.btn_recognize_answer_card.setEnabled(True)
        else:
            self.answer_card_status_label.setText("当前标准答案卡：未上传")
            self.btn_recognize_answer_card.setEnabled(False)
            self.answer_card_recog_status.setText("")

    def _on_recognize_answer_card(self):
        """识别标准答案卡，自动生成标准答案。"""
        # 双重读取路径：settings 为主，_answer_card_path 为兜底
        card_path = self.settings.get("answer_card_image_path", "")
        if (not card_path or not os.path.exists(card_path)) and self._answer_card_path:
            card_path = self._answer_card_path
        if not card_path or not os.path.exists(card_path):
            QMessageBox.warning(self, "提示", "请先上传标准答案卡图片")
            return

        # 获取配置路径
        config_path = self._get_grader_config_path()
        if not os.path.exists(config_path):
            QMessageBox.warning(self, "配置缺失",
                f"模板配置文件不存在:\n{config_path}\n\n请先选择或新建模板配置")
            return

        self.btn_recognize_answer_card.setEnabled(False)
        self.btn_recognize_answer_card.setText("正在识别...")
        self.answer_card_recog_status.setText("正在识别标准答案卡...")
        QApplication.processEvents()

        try:
            # 用当前配置创建干净 OMRGrader
            grader = OMRGrader(config_path)

            # ---- DEBUG ----
            import inspect
            # 用 OMRGrader.load_image 一次性加载（detect_answers 内部会再次加载）
            card_img = OMRGrader.load_image(card_path)
            print("[ANSWER CARD DEBUG] OMRGrader file =", inspect.getfile(OMRGrader))
            print("[ANSWER CARD DEBUG] config_path =", config_path)
            print("[ANSWER CARD DEBUG] card_path =", card_path)
            print("[ANSWER CARD DEBUG] card image size =", card_img.shape[1], "x", card_img.shape[0])
            print("[ANSWER CARD DEBUG] template =", grader.template_w, grader.template_h)
            print("[ANSWER CARD DEBUG] same_size =", card_img.shape[1] == grader.template_w and card_img.shape[0] == grader.template_h)
            print("[ANSWER CARD DEBUG] profile_id =", self.current_profile_id or "(默认)")
            print("[ANSWER CARD DEBUG] questions count =", len(grader.questions))
            print("[ANSWER CARD DEBUG] Q1 ROI =", grader.questions[0]["options"])

            detect_result = grader.detect_answers(card_path)
            questions = detect_result["questions"]

            print("[ANSWER CARD DEBUG] detect_result questions keys =", sorted(questions.keys()))
            for q_id in sorted(questions.keys())[:5]:
                info = questions[q_id]
                print(f"[ANSWER CARD DEBUG]   Q{q_id}: answer={info.get('answer')}, "
                      f"flag={info.get('flag')}, filled={info.get('filled_options')}, "
                      f"ratios={info.get('ratios')}")

            # 验证题目数量
            expected_ids = set(q["id"] for q in grader.questions)
            detected_ids = set(questions.keys())
            if detected_ids != expected_ids:
                missing = expected_ids - detected_ids
                extra = detected_ids - expected_ids
                msg = f"识别题目数与模板配置不一致。\n模板: {len(expected_ids)} 题\n识别: {len(detected_ids)} 题"
                if missing:
                    msg += f"\n未识别: {sorted(missing)}"
                if extra:
                    msg += f"\n多余: {sorted(extra)}"
                QMessageBox.warning(self, "识别失败", msg)
                return

            # 收集正常 / 异常题目
            answer_key = {}
            abnormal = []
            question_options = {
                q["id"]: set(q.get("options", {}).keys())
                for q in grader.questions
            }
            for q_id in sorted(questions.keys()):
                info = questions[q_id]
                flag = info.get("flag", "UNANSWERED")
                ans = info.get("answer", "?")
                valid_set = question_options.get(q_id, set(
                    grader.config.get("option_labels", ["A", "B", "C", "D"])
                ))
                filled = info.get("filled_options", [])
                ans_ok = (
                    flag == "OK"
                    and isinstance(ans, str)
                    and len(ans) >= 1
                    and all(ch in valid_set for ch in ans)
                )
                multi_ok = (
                    flag == "MULTI"
                    and isinstance(filled, list)
                    and len(filled) >= 2
                    and all(ch in valid_set for ch in filled)
                )
                if ans_ok:
                    answer_key[q_id] = "".join(sorted(ans))
                elif multi_ok:
                    answer_key[q_id] = "".join(sorted(filled))
                else:
                    reason_map = {
                        "UNANSWERED": "未填涂",
                        "MULTI": "多选",
                        "UNCERTAIN": "不确定",
                    }
                    reason = reason_map.get(flag, str(flag))
                    abnormal.append((q_id, reason, ans))

            if abnormal:
                lines = ["标准答案卡存在异常，无法直接作为标准答案：", ""]
                for q_id, reason, ans in abnormal[:12]:
                    lines.append(f"  第 {q_id} 题：{reason}" + (f"（识别为 {ans}）" if str(ans) not in ("?", "") else ""))
                if len(abnormal) > 12:
                    lines.append(f"  ... 共 {len(abnormal)} 题异常")
                lines += ["", "请重新上传标准答案卡，或手动输入标准答案。"]
                self.answer_card_recog_status.setText(
                    f"识别完成：{len(answer_key)} 题正常，{len(abnormal)} 题异常，请人工检查")
                QMessageBox.warning(self, "部分识别失败", "\n".join(lines))

                # 已识别正常题填入输入框供参考
                if answer_key:
                    # 有异常但也填入正常题供参考
                    has_multi2 = any(len(str(v)) > 1 for v in answer_key.values())
                    if has_multi2:
                        answer_str = ",".join(
                            answer_key.get(q_id, "?") for q_id in sorted(expected_ids)
                        )
                    else:
                        answer_str = "".join(
                            answer_key.get(q_id, "?") for q_id in sorted(expected_ids)
                        )
                    self.answer_input.setText(answer_str)

                # 显示标注图便于检查
                annotated = detect_result.get("annotated_image")
                if annotated is not None:
                    self._display_image = annotated
                    self.image_hint.setText("标准答案卡识别结果 (有异常)")
                    self._show_image(annotated)
            else:
                # 全部正常：多选答案用逗号分隔
                has_multi = any(len(str(v)) > 1 for v in answer_key.values())
                if has_multi:
                    answer_str = ",".join(
                        answer_key[q_id] for q_id in sorted(expected_ids)
                    )
                else:
                    answer_str = "".join(
                        answer_key[q_id] for q_id in sorted(expected_ids)
                    )
                self.answer_input.setText(answer_str)

                # 同步 valid_options（确保解析一致）
                cfg_labels = grader.config.get("option_labels", ["A", "B", "C", "D"])
                self.valid_options = list(cfg_labels)

                try:
                    self.standard_answers = parse_answer(answer_str, self.valid_options)
                except ValueError as e:
                    QMessageBox.warning(self, "解析失败",
                        f"识别结果无法解析为有效标准答案:\n{str(e)}\n\n"
                        "答案字符串已填入输入框，请人工检查后点击「使用标准答案」。")
                    return

                total = len(self.standard_answers)
                answers_str = " ".join(
                    f"{q}:{a}" for q, a in self.standard_answers.items()
                )
                self.answer_parsed_label.setText(f"已解析答案 ({total}题): {answers_str}")
                self._update_grade_button()
                self.answer_card_recog_status.setText(
                    f"识别成功：共 {total} 题，答案已自动填入并生效")
                print(f"[ANSWER CARD DEBUG] SUCCESS: {total} questions, answer_str={answer_str}")

                annotated = detect_result.get("annotated_image")
                if annotated is not None:
                    self._display_image = annotated
                    self.image_hint.setText("标准答案卡识别结果 (全部正确)")
                    self._show_image(annotated)

                QMessageBox.information(self, "识别成功",
                    f"标准答案卡识别成功：共 {total} 题。\n\n"
                    "标准答案已自动填入并生效，可直接进行阅卷。")

        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "识别失败", f"标准答案卡识别出错:\n{str(e)}")
            self.answer_card_recog_status.setText(f"识别失败: {str(e)[:60]}")
        finally:
            self.btn_recognize_answer_card.setEnabled(True)
            self.btn_recognize_answer_card.setText("识别标准答案卡")

    # ==================== 单张阅卷 ====================
    def _on_start_grade(self):
        if not self.standard_answers:
            QMessageBox.warning(self, "提示", "请先输入并使用标准答案"); return
        if not self.student_image_path:
            QMessageBox.warning(self, "提示", "请先上传学生答题卡"); return
        if not self._template_available:
            QMessageBox.warning(self, "提示", "请先上传标准答题卡模板或选择模板配置"); return
        if not self.template_options_valid:
            QMessageBox.warning(self, "模板不匹配",
                "当前模板配置与选项设置不匹配，请检查模板选项坐标。"); return

        self.btn_grade.setEnabled(False)
        self.btn_grade.setText("正在阅卷...")
        QApplication.processEvents()

        try:
            # 使用 profile 配置（如有）或默认配置，创建干净 OMRGrader
            import inspect
            config_path = self._get_grader_config_path()
            self.grader = OMRGrader(config_path)

            # 同步 valid_options（从实际加载的配置读取，确保一致）
            cfg_labels = self.grader.config.get("option_labels", ["A", "B", "C", "D"])
            self.valid_options = list(cfg_labels)

            print("[UI DEBUG] OMRGrader file =", inspect.getfile(OMRGrader))
            print("[UI DEBUG] config_path =", config_path)
            print("[UI DEBUG] profile_id =", self.current_profile_id or "(默认)")
            print("[UI DEBUG] answer_key =", self.standard_answers)
            print("[UI DEBUG] template =", self.grader.template_w, self.grader.template_h)
            print("[UI DEBUG] Q1 ROI =", self.grader.questions[0]["options"])

            self.detect_result = self.grader.detect_answers(self.student_image_path)
            sa = self.detect_result["questions"]
            self.grade_result = self.grader.grade(sa, self.standard_answers)
            self._display_results()
            annotated = self.detect_result.get("annotated_image")
            if annotated is not None:
                self._display_image = annotated
                self.image_hint.setText("阅卷结果 (绿=正确, 红=多选/未填, 黄=不确定)")
                self._show_image(annotated)
        except Exception as e:
            QMessageBox.critical(self, "阅卷失败", f"阅卷过程出错:\n{str(e)}")
        finally:
            self.btn_grade.setEnabled(True)
            self.btn_grade.setText("开始阅卷")

    def _display_results(self):
        if self.grade_result is None: return
        gr = self.grade_result
        self.score_label.setText(f"得分: {gr['score']} 分")
        self.correct_label.setText(f"正确题数: {gr['correct']} / {gr['total']}")
        ws = ", ".join(str(q) for q in gr["wrong_questions"]) if gr["wrong_questions"] else "无"
        self.wrong_label.setText(f"错题: {ws}")
        rs = ", ".join(str(q) for q in gr["review_questions"]) if gr["review_questions"] else "无"
        self.review_label.setText(f"需复核: {rs}")

    # ==================== 批量阅卷 ====================
    def _on_select_batch_students(self):
        fps, _ = QFileDialog.getOpenFileNames(
            self, "批量选择学生答题卡图片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp)")
        if not fps: return
        self.batch_student_image_paths = list(fps)
        self._update_batch_status()
        self._update_batch_grade_button()
        self._clear_batch_table()

    def _on_clear_batch_students(self):
        self.batch_student_image_paths = []
        self._clear_batch_table()
        self._update_batch_status()
        self._update_batch_grade_button()

    def _on_start_batch_grade(self):
        if not self.standard_answers:
            QMessageBox.warning(self, "提示", "请先输入并使用标准答案"); return
        if not self._template_available:
            QMessageBox.warning(self, "提示", "请先上传标准答题卡模板"); return
        if not self.batch_student_image_paths:
            QMessageBox.warning(self, "提示", "请先批量选择学生答题卡"); return
        if not self.template_options_valid:
            QMessageBox.warning(self, "模板不匹配",
                "当前模板配置与选项设置不匹配，请检查模板选项坐标。"); return

        self._set_batch_buttons_enabled(False)
        self.btn_start_batch.setText("正在批量阅卷...")
        self._clear_batch_table()
        self.batch_table.setVisible(True)

        # 使用 profile 配置（如有）或默认配置，创建干净 OMRGrader
        import inspect
        config_path = self._get_grader_config_path()
        self.grader = OMRGrader(config_path)

        # 同步 valid_options
        cfg_labels = self.grader.config.get("option_labels", ["A", "B", "C", "D"])
        self.valid_options = list(cfg_labels)

        print("[UI BATCH DEBUG] OMRGrader file =", inspect.getfile(OMRGrader))
        print("[UI BATCH DEBUG] config_path =", config_path)
        print("[UI BATCH DEBUG] profile_id =", self.current_profile_id or "(默认)")
        print("[UI BATCH DEBUG] answer_key =", self.standard_answers)
        print("[UI BATCH DEBUG] template =", self.grader.template_w, self.grader.template_h)
        print("[UI BATCH DEBUG] Q1 ROI =", self.grader.questions[0]["options"])

        total = len(self.batch_student_image_paths)
        sc, fc = 0, 0
        for idx, ip in enumerate(self.batch_student_image_paths, 1):
            try:
                dr = self.grader.detect_answers(ip)
                sa = dr["questions"]
                gr = self.grader.grade(sa, self.standard_answers)
                self._append_batch_result_row(idx, ip, "成功", gr)
                sc += 1
            except Exception as e:
                self._append_batch_result_row(idx, ip, "失败", error_message=str(e))
                fc += 1
            self.batch_status_label.setText(f"批量阅卷进行中… 共 {total} 张，已处理 {idx} 张")
            QApplication.processEvents()

        self.batch_status_label.setText(f"批量阅卷完成：共 {total} 张，成功 {sc} 张，失败 {fc} 张")
        self._set_batch_buttons_enabled(True)
        self._update_export_buttons_status()
        self.btn_start_batch.setText("开始批量阅卷")

    def _append_batch_result_row(self, idx, fp, status, gr=None, error_message=""):
        row = self.batch_table.rowCount()
        self.batch_table.insertRow(row)
        fn = os.path.basename(fp)

        # 同时记录到 batch_results 供导出使用
        row_data = {
            "序号": idx,
            "文件名": fn,
            "识别状态": status,
        }

        self._set_cell(row, self.COL_INDEX, str(idx))
        self._set_cell(row, self.COL_FILENAME, fn)
        it = QTableWidgetItem(status)
        it.setForeground(Qt.darkGreen if status == "成功" else Qt.red)
        self.batch_table.setItem(row, self.COL_STATUS, it)
        if status == "成功" and gr:
            self._set_cell(row, self.COL_SCORE, str(gr["score"]))
            self._set_cell(row, self.COL_CORRECT, str(gr["correct"]))
            self._set_cell(row, self.COL_TOTAL, str(gr["total"]))
            self._set_cell(row, self.COL_WRONG, self._fmt(gr.get("wrong_questions", [])))
            self._set_cell(row, self.COL_REVIEW, self._fmt(gr.get("review_questions", [])))
            self._set_cell(row, self.COL_ERROR, "")
            row_data["得分"] = gr["score"]
            row_data["正确题数"] = gr["correct"]
            row_data["总题数"] = gr["total"]
            row_data["错题"] = self._fmt(gr.get("wrong_questions", []))
            row_data["需复核"] = self._fmt(gr.get("review_questions", []))
            row_data["错误信息"] = ""
        else:
            for c in (self.COL_SCORE, self.COL_CORRECT, self.COL_TOTAL, self.COL_WRONG, self.COL_REVIEW):
                self._set_cell(row, c, "-")
            self._set_cell(row, self.COL_ERROR, error_message)
            row_data["得分"] = "-"
            row_data["正确题数"] = "-"
            row_data["总题数"] = "-"
            row_data["错题"] = "-"
            row_data["需复核"] = "-"
            row_data["错误信息"] = error_message

        self.batch_results.append(row_data)

    def _set_cell(self, r, c, t):
        it = QTableWidgetItem(t); it.setTextAlignment(Qt.AlignCenter)
        self.batch_table.setItem(r, c, it)

    def _clear_batch_table(self):
        self.batch_table.setRowCount(0); self.batch_table.setVisible(False)
        self.batch_results = []
        self._update_export_buttons_status()

    def _update_batch_status(self):
        n = len(self.batch_student_image_paths)
        self.batch_status_label.setText(f"已选择 {n} 张学生答题卡" if n else "批量列表：未选择")

    def _update_batch_grade_button(self):
        self.btn_start_batch.setEnabled(len(self.batch_student_image_paths) > 0)

    def _set_batch_buttons_enabled(self, e):
        self.btn_select_batch.setEnabled(e)
        self.btn_clear_batch.setEnabled(e)
        self.btn_start_batch.setEnabled(e)

    # ==================== 导出功能 ====================

    def _update_export_buttons_status(self):
        """根据 batch_results 是否有数据，控制导出按钮的启用/禁用状态。"""
        has_results = len(self.batch_results) > 0
        self.btn_export_excel.setEnabled(has_results)
        self.btn_export_csv.setEnabled(has_results)

    def _on_export_excel(self):
        """导出 Excel 按钮回调。"""
        if not self.batch_results:
            QMessageBox.warning(self, "提示", "暂无批量阅卷结果，请先进行批量阅卷。")
            return

        default_dir = ensure_results_dir()
        default_path = os.path.join(default_dir, "阅卷结果.xlsx")

        save_path, _ = QFileDialog.getSaveFileName(
            self, "导出 Excel", default_path,
            "Excel 文件 (*.xlsx)",
        )
        if not save_path:
            return

        try:
            export_results_to_excel(self.batch_results, save_path)
            fname = os.path.basename(save_path)
            QMessageBox.information(self, "导出成功", f"Excel 导出成功：{fname}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"导出 Excel 时出错：\n{str(e)}")

    def _on_export_csv(self):
        """导出 CSV 按钮回调。"""
        if not self.batch_results:
            QMessageBox.warning(self, "提示", "暂无批量阅卷结果，请先进行批量阅卷。")
            return

        default_dir = ensure_results_dir()
        default_path = os.path.join(default_dir, "阅卷结果.csv")

        save_path, _ = QFileDialog.getSaveFileName(
            self, "导出 CSV", default_path,
            "CSV 文件 (*.csv)",
        )
        if not save_path:
            return

        try:
            export_results_to_csv(self.batch_results, save_path)
            fname = os.path.basename(save_path)
            QMessageBox.information(self, "导出成功", f"CSV 导出成功：{fname}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"导出 CSV 时出错：\n{str(e)}")

    @staticmethod
    def _fmt(vals):
        return ", ".join(str(v) for v in sorted(vals)) if vals else "无"

    # ==================== 辅助 ====================

    def _get_grader_config_path(self) -> str:
        """获取当前应使用的 OMRGrader 配置路径。

        优先级:
            1. 已选 profile 的 template_config.json
            2. 默认 config/template_config.json（演示配置）
        """
        if self.current_profile_id and self.current_profile_config_path:
            if os.path.exists(self.current_profile_config_path):
                return self.current_profile_config_path
        return resource_path(os.path.join("config", "template_config.json"))

    def _update_grade_button(self):
        ready = (
            self.standard_answers is not None
            and bool(self.student_image_path)
            and self._template_available
            and self.template_options_valid
        )
        self.btn_grade.setEnabled(ready)
