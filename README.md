# 答题卡自动阅卷系统

基于 PyQt5 + OpenCV 的桌面端 OMR（光学标记识别）阅卷工具。支持普通图片模板标定、标准答案卡识别、单张阅卷、批量阅卷和 Excel/CSV 导出。

## 功能

| 功能 | 说明 |
|------|------|
| 模板配置管理 | 新建、切换、删除模板 profile，每个 profile 保存模板图片、ROI 坐标、题型和选项配置 |
| 半自动模板标定 | 上传空白答题卡，自动检测圆圈/方框选项区域，生成模板配置 |
| 多布局识别 | 支持单列、双列、三列和自动识别，适配 CET-4 风格多题块答题卡 |
| 混合题型 | 支持单选、多选、范围题型设置，如 1-10 单选、11-20 多选 |
| 混合选项数 | 支持每题不同选项数量，如前面 A-D，后面 A-H |
| 模板编辑器 | 点击预览选中 ROI，可移动、缩放、删除或新增选项框 |
| 标准答案 | 支持手动输入，也支持上传已填涂标准答案卡自动识别 |
| 阅卷评分 | 支持单选精确匹配、多选集合匹配，输出错题和需复核题 |
| 批量阅卷 | 批量选择学生答题卡，统一识别、评分并导出结果 |
| 导出 | 支持 `.xlsx` 和 UTF-8 BOM `.csv` |

## 环境

- Windows
- Python 3.8+
- 依赖见 `requirements.txt`

安装依赖：

```bash
pip install -r requirements.txt
pip install pyinstaller
```

运行源码版：

```bash
python main.py
```

## 使用流程

### 1. 新建模板

1. 启动程序，点击「新建模板配置」。
2. 输入模板名称。
3. 上传一张未填涂的空白答题卡图片。
4. 设置题目数量、选项集合、选项形状和排列方式。
5. 如果整张卷可能出现 A-H，请选择 `A-H 八选项` 或自定义 `ABCDEFGH`；程序会按每题实际检测到的选项保存 ROI。
6. 设置题型：全部单选、全部多选，或用范围设置混合题型。
7. 点击「自动检测选项区域」。
8. 在预览图中检查绿色选项框，必要时手动微调。
9. 点击「保存模板配置」。

### 2. 设置标准答案

可以使用两种方式：

- 手动输入：单选可写连续字符串，如 `ACDB`；多选/混合答案建议用逗号分隔，如 `A,AC,BD,D`。
- 标准答案卡识别：上传已按正确答案填涂的答题卡，点击「识别标准答案卡」。

标准答案卡识别复用 `OMRGrader.detect_answers()`。如果模板题型未设置为多选，程序仍会把 `MULTI + filled_options` 转换为多选标准答案，以提高容错性。

### 3. 单张阅卷

1. 上传学生答题卡。
2. 点击「开始阅卷」。
3. 查看得分、正确题数、错题、需复核题。
4. 标注图中会显示每题识别结果。

### 4. 批量阅卷

1. 点击「批量选择学生答题卡」。
2. 选择多张图片。
3. 点击「开始批量阅卷」。
4. 结果可导出为 Excel 或 CSV。

## 答案格式

| 场景 | 示例 | 说明 |
|------|------|------|
| 全部单选 | `ACDB` | 每个字符表示一道题 |
| 含多选 | `A,AC,BD,D` | 用逗号或分号分隔，每段一道题 |
| 多选顺序 | `CA` | 会标准化为 `AC` |

## 模板配置说明

模板配置位于用户数据目录下的 `template_profiles/<profile_id>/template_config.json`，核心字段如下：

```json
{
  "profile_name": "CET-4 30Q all multi",
  "template": { "width": 1240, "height": 1754 },
  "layout_mode": "double_column",
  "option_shape": "circle",
  "option_labels": ["A", "B", "C", "D"],
  "question_count": 30,
  "question_types": {
    "1": "multiple",
    "2": "multiple"
  },
  "questions": [
    {
      "id": 1,
      "options": {
        "A": { "x": 120, "y": 430, "w": 28, "h": 28 },
        "B": { "x": 165, "y": 430, "w": 28, "h": 28 },
        "C": { "x": 210, "y": 430, "w": 28, "h": 28 },
        "D": { "x": 255, "y": 430, "w": 28, "h": 28 }
      }
    }
  ]
}
```

说明：

- `option_labels` 是整张卷可能出现的选项全集。
- 每道题的实际选项以 `questions[].options` 为准，所以允许某些题是 A-D，另一些题是 A-H。
- `question_types` 支持 `single` 和 `multiple`。
- 评分时多选题按集合比较，忽略选项顺序。

## 项目结构

```text
omr_pyqt_grader/
├── main.py
├── requirements.txt
├── OMRGrader.spec
├── README.md
├── assets/
├── config/
├── docs/
├── omr_grader/
│   ├── answer_parser.py
│   ├── app_paths.py
│   ├── exporter.py
│   ├── omr_core.py
│   ├── template_calibrator.py
│   └── ui_main.py
└── results/
```

## 打包 exe

项目提供 `OMRGrader.spec`，推荐使用 spec 打包：

```bash
pyinstaller OMRGrader.spec --clean --noconfirm
```

打包完成后，产物位于：

```text
dist/OMRGrader/OMRGrader.exe
```

`build/` 和 `dist/` 是打包产物目录，通常不提交到 Git；需要发布时可把 `dist/OMRGrader` 压缩后上传到 Release。

## 开发检查

语法检查：

```bash
python -m py_compile omr_grader\template_calibrator.py omr_grader\ui_main.py omr_grader\omr_core.py
```

打包前建议删除旧产物：

```powershell
Remove-Item -Recurse -Force build, dist
```

## 技术栈

| 组件 | 库 |
|------|----|
| GUI | PyQt5 |
| 图像处理 | OpenCV |
| 数值计算 | NumPy |
| 表格导出 | pandas, openpyxl |
| 打包 | PyInstaller |

## 说明

本项目适合固定版式答题卡的批量识别。模板自动检测完成后，务必检查预览图中的 ROI 是否覆盖真实选项圆/框；扫描歪斜、拍照阴影、过低分辨率、填涂过浅都会影响识别稳定性。
