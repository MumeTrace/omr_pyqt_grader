# 文件路径: omr_pyqt_grader/omr_grader/ui_main.py
# 功能: PyQt5 主界面 — 模板配置管理 + 半自动标定 + 选项配置 + 单张/批量阅卷

import os
import time
from typing import Optional, List

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer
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


# ==================== 模板标定对话框 ====================

class TemplateCalibrationDialog(QDialog):
    """半自动模板标定对话框。

    老师输入参数 → 上传空白模板 → 自动检测 ROI → 预览确认 → 保存配置。
    """

    PRESET_OPTIONS = {
        "A-D 四选项": ["A", "B", "C", "D"],
        "A-E 五选项": ["A", "B", "C", "D", "E"],
        "A-F 六选项": ["A", "B", "C", "D", "E", "F"],
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("新建模板配置 — 半自动标定")
        self.setMinimumSize(700, 600)
        self.resize(750, 650)

        # 状态
        self.template_image_path: str = ""
        self.detected_config: Optional[dict] = None
        self.preview_image: Optional[np.ndarray] = None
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

        # 布局模式
        layout_row = QHBoxLayout()
        layout_row.addWidget(QLabel("排列方式:"))
        self.combo_layout = QComboBox()
        self.combo_layout.addItems(["单列纵向", "双列纵向", "多列网格"])
        layout_row.addWidget(self.combo_layout)
        layout_row.addStretch()
        main_layout.addLayout(layout_row)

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

        # 预览区域
        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumHeight(300)
        self.preview_label.setStyleSheet(
            "border: 1px dashed #AAA; border-radius: 6px;"
        )
        self.preview_label.setText("预览区域")
        main_layout.addWidget(self.preview_label, stretch=1)

    # ---- 事件 ----

    def _on_option_type_changed(self, text: str):
        self.input_custom_options.setVisible(text == "自定义")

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

        self.btn_detect.setEnabled(False)
        self.btn_detect.setText("正在检测...")
        QApplication.processEvents()

        try:
            config, preview, err = self.calibrator.generate_config(
                self.template_image_path, q_count, valid_opts, layout_mode,
            )
        except Exception as e:
            config, preview, err = None, None, str(e)

        self.btn_detect.setEnabled(True)
        self.btn_detect.setText("自动检测选项区域")

        if config is None:
            self.detected_config = None
            self.preview_image = None
            self.btn_save.setEnabled(False)
            self.detect_status.setText(f"检测失败: {err}")
            self.preview_label.setText("检测失败")
            QMessageBox.warning(self, "检测失败", err)
            return

        self.detected_config = config
        # 注入 profile_name
        name = self.input_name.text().strip()
        if name:
            self.detected_config["profile_name"] = name

        self.preview_image = preview
        self.btn_save.setEnabled(True)

        total = q_count * len(valid_opts)
        detected = len(config["questions"]) * len(valid_opts)
        self.detect_status.setText(
            f"检测成功！期望 {total} 个选项框，已检测 {detected} 个。请确认后保存。"
        )

        self._show_preview(preview)

    def _on_save(self):
        if self.detected_config is None:
            QMessageBox.warning(self, "提示", "请先成功检测后再保存")
            return

        name = self.input_name.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "请输入模板名称")
            return

        reply = QMessageBox.question(
            self, "确认保存",
            "请确认标注框是否覆盖每个选项区域。\n\n确认无误后点击「是」保存配置。",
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
        if self.preview_image is not None:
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
                return

        # 回退到内置默认配置
        self._load_fallback_template()

    def _load_fallback_template(self):
        """回退加载内置默认 config/template_config.json。"""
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
        group = QGroupBox("标准答案卡（预留·暂不自动识别）"); gl = QVBoxLayout(group)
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
        gl.addLayout(br); layout.addWidget(group)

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

        # 重载 grader
        try:
            self.grader.reload_config(config_path)
        except Exception as e:
            QMessageBox.warning(self, "加载失败", f"无法加载模板配置: {str(e)}")
            return

        # 从配置读取 option_labels
        cfg = self.grader.config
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
        self._adapt_template_size(dst)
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
        try:
            img = OMRGrader.load_image(image_path)
            nh, nw = img.shape[:2]
        except Exception: return
        ow, oh = self.grader.template_w, self.grader.template_h
        if nw != ow or nh != oh:
            self.grader.rescale_to_template(nw, nh)
            QMessageBox.information(
                self, "模板已适配",
                f"模板尺寸已从 {ow}×{oh} 自动适配为 {nw}×{nh}。")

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
        for q_cfg in self.grader.questions:
            q_id = q_cfg["id"]
            cfg_opts = set(q_cfg["options"].keys())
            missing = [o for o in self.valid_options if o not in cfg_opts]
            if missing: missing_map[q_id] = missing

        if missing_map:
            self.template_options_valid = False
            lines = ["当前模板配置与选项设置不匹配。",
                      f"当前选项设置：{'、'.join(self.valid_options)}",
                      "以下题目缺少选项坐标："]
            for q_id, missed in missing_map.items():
                lines.append(f"  第 {q_id} 题缺少：{'、'.join(missed)}")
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
        QMessageBox.information(self, "已保存",
            "标准答案卡已保存，本阶段暂不自动识别。\n\n标准答案仍需通过手动输入获得。")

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

    def _update_answer_card_status(self):
        path = self.settings.get("answer_card_image_path", "")
        if path and os.path.exists(path):
            self.answer_card_status_label.setText(f"当前标准答案卡：{os.path.basename(path)}")
        else:
            self.answer_card_status_label.setText("当前标准答案卡：未上传")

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
        self.btn_start_batch.setText("开始批量阅卷")

    def _append_batch_result_row(self, idx, fp, status, gr=None, error_message=""):
        row = self.batch_table.rowCount()
        self.batch_table.insertRow(row)
        fn = os.path.basename(fp)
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
        else:
            for c in (self.COL_SCORE, self.COL_CORRECT, self.COL_TOTAL, self.COL_WRONG, self.COL_REVIEW):
                self._set_cell(row, c, "-")
            self._set_cell(row, self.COL_ERROR, error_message)

    def _set_cell(self, r, c, t):
        it = QTableWidgetItem(t); it.setTextAlignment(Qt.AlignCenter)
        self.batch_table.setItem(r, c, it)

    def _clear_batch_table(self):
        self.batch_table.setRowCount(0); self.batch_table.setVisible(False)

    def _update_batch_status(self):
        n = len(self.batch_student_image_paths)
        self.batch_status_label.setText(f"已选择 {n} 张学生答题卡" if n else "批量列表：未选择")

    def _update_batch_grade_button(self):
        self.btn_start_batch.setEnabled(len(self.batch_student_image_paths) > 0)

    def _set_batch_buttons_enabled(self, e):
        self.btn_select_batch.setEnabled(e)
        self.btn_clear_batch.setEnabled(e)
        self.btn_start_batch.setEnabled(e)

    @staticmethod
    def _fmt(vals):
        return ", ".join(str(v) for v in sorted(vals)) if vals else "无"

    # ==================== 辅助 ====================
    def _update_grade_button(self):
        ready = (
            self.standard_answers is not None
            and bool(self.student_image_path)
            and self._template_available
            and self.template_options_valid
        )
        self.btn_grade.setEnabled(ready)
