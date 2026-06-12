# 答题卡自动阅卷系统

基于 PyQt5 + OpenCV 的桌面端 OMR（光学标记识别）答题卡自动阅卷工具，无需专用硬件，普通扫描仪或手机拍照即可使用。

## 功能列表

| 功能 | 说明 |
|------|------|
| 模板配置管理 | 新建/切换/删除模板 profile，每个 profile 包含模板图片和 ROI 坐标配置 |
| 半自动模板标定 | 上传空白答题卡 → 自动检测选项圆圈/方框 → 生成 `template_config.json` |
| 模板编辑器 | 预览图中点击选中/移动/缩放/删除/新增 ROI，手动微调检测结果 |
| 单张阅卷 | 上传学生答题卡，一键阅卷，显示得分、错题、需复核，标注图可视化 |
| 标准答案卡识别 | 上传已填涂的标准答案卡，自动识别所有题目的正确选项 |
| 批量阅卷 | 批量选择学生答题卡，逐张识别，表格展示结果 |
| Excel / CSV 导出 | 批量结果导出为 .xlsx 或 .csv（UTF-8 BOM） |
| 深浅主题切换 | 支持浅色/深色两种主题 |

## 快速开始

### 环境

- Python 3.8+
- Windows 

### 安装

```bash
pip install -r requirements.txt
```

### 运行

```bash
python main.py
```

## 使用指南

### 方式一：默认演示配置（快速体验）

1. 启动程序，左侧显示默认模板图片（800×1100，10 题 A-D）
2. 在「标准答案」输入框输入答案字符串（如 `ACDBABCDAC`），点击「使用标准答案」
3. 上传学生答题卡图片，点击「开始阅卷」

### 方式二：新建模板配置（正式使用）

**步骤 1 — 新建模板**
1. 在「模板配置管理」区域点击「新建模板配置」
2. 填写模板名称（如"高三英语 20 题 A-D"）
3. 上传一张**空白**答题卡模板图片（未填涂的原始答题卡）
4. 设置题目数量、选项集合、选项形状（圆圈/方框）、排列方式
5. 点击「自动检测选项区域」

**步骤 2 — 检查与微调**
6. 预览图中会显示所有检测到的选项框（红色 = 当前选中，绿色 = 其他）
7. **点击**预览图中的任意选项框可选中它
8. 使用「左移/右移/上移/下移」微调位置（每次 5px），「放大/缩小」调整尺寸
9. 可删除选中的框或新增缺失的框
10. 确认所有框覆盖正确后，点击「保存模板配置」

**步骤 3 — 设置标准答案**

方式 A — 手动输入：在「标准答案」输入框输入答案字符串（如 `ACDBABCDAC...`），点击「使用标准答案」。

方式 B — 自动识别：上传一张已填涂正确答案的「标准答案卡」，点击「识别标准答案卡」，程序自动解析出每题的标准选项。

**步骤 4 — 阅卷**
11. 上传学生答题卡，点击「开始阅卷」
12. 查看得分、正确题数、错题号、需复核题号
13. 需复核的题目包括：未填涂、多选、填涂不清晰导致置信度低的情况

### 批量阅卷

1. 在「批量阅卷」区域点击「批量选择学生答题卡」
2. 选择多张图片后点击「开始批量阅卷」
3. 结果在表格中展示：序号、文件名、识别状态、得分、正确题数、错题、需复核
4. 点击「导出 Excel」或「导出 CSV」保存结果

## 核心算法

### OMR 识别流水线 (`omr_core.py`)

#### 1. 图像预处理 `_preprocess()`

```
输入彩色图 → cv2.cvtColor(COLOR_BGR2GRAY) 灰度化
           → cv2.GaussianBlur(5x5) 高斯去噪
           → cv2.createCLAHE(clipLimit=2.0, tileGridSize=8x8) 自适应直方图均衡化
           → cv2.adaptiveThreshold(ADAPTIVE_GAUSSIAN, blockSize=21, C=10) 二值化
输出: (gray, equalized, binary)
```

| 参数 | 值 | 作用 |
|------|:--:|------|
| CLAHE_CLIP | 2.0 | 限制对比度放大，防止噪声过度增强 |
| CLAHE_TILE | 8×8 | 分块大小，小块更精细但更慢 |
| ADAPTIVE_BLOCK | 21 | 自适应阈值邻域大小 |
| ADAPTIVE_C | 10 | 从均值减去的常数，值越大二值化越"黑" |

#### 2. 答题卡定位 `_detect_card_corners()`

三级降级策略：

| 优先级 | 策略 | 条件 | 说明 |
|:------:|------|------|------|
| 1 | 最大外框四边形 | 面积 ≥ 图片 50% 且宽高 ≥ 图片 60% | 检测 `RETR_EXTERNAL` 轮廓，`approxPolyDP` 拟合四边形 |
| 2 | 四角定位标记 | 四角 1/5 区域内轮廓质心 | 传统定位点方案 |
| 3 | 图片四角兜底 | 直接取 (0,0), (w,0), (0,h), (w,h) | 无边框时的兜底 |

#### 3. 透视校正

角点排序 `_order_points()`：`sum(x+y)` 最小=左上、最大=右下；`diff(y-x)` 最小=右上、最大=左下。

```
cv2.getPerspectiveTransform(src_ordered, dst_points)
cv2.warpPerspective(img, M, (template_w, template_h))
```

**同尺寸跳过优化**：若输入图尺寸与模板 `(template_w, template_h)` 完全一致，跳过定位和透视校正，直接使用原图——避免内部文字/题号被误检测为角点。

#### 4. 填涂分析 `_analyze_fill()`

对每个选项的 ROI 矩形区域：

| 步骤 | 操作 | 目的 |
|------|------|------|
| 1 | `cv2.threshold(OTSU + BINARY_INV)` | 自适应二值化，填涂区域变为白色 |
| 2 | `cv2.morphologyEx(OPEN + CLOSE, 3x3)` | 形态学开闭运算，去除噪点和断裂 |
| 3 | `cv2.countNonZero()` | 统计白色像素数 |
| 4 | `cv2.connectedComponentsWithStats()` | 计算最大连通域面积 |
| 5 | 中心区域密度 | 取 ROI 中间 50%（x: 25%~75%, y: 25%~75%）统计白色占比 |

**多特征融合打分**：

```
fill_score = 0.75 × center_density + 0.25 × connected_ratio
```

| 特征 | 权重 | 填涂圆圈典型值 | 空心圆圈典型值 | 设计意图 |
|------|:--:|:--:|:--:|------|
| `center_density` | 75% | 0.8~1.0 | 0.0~0.05 | 空心圆边框在边缘，中心为空 |
| `connected_ratio` | 25% | 0.5~0.7 | 0.05~0.1 | 辅助排除孤立噪点 |

#### 5. 答题判定 `_determine_answer()`

| 判定条件 | flag | answer |
|----------|------|--------|
| 所有选项 `fill_score < 0.20` | `UNANSWERED` | `?` |
| ≥2 个选项 `fill_score ≥ 0.20` | `MULTI` | `MULTI` |
| 仅 1 个达标，但 `max - 2nd < 0.08` | `UNCERTAIN` | 最高分选项 |
| 仅 1 个达标，且 `max - 2nd ≥ 0.08` | `OK` | 最高分选项 |

| 阈值 | 值 | 意义 |
|------|:--:|------|
| `FILL_THRESHOLD` | 0.20 | 判定"已填涂"的最低 fill_score |
| `UNCERTAIN_GAP` | 0.08 | 最大值与次大值的差距阈值 |

#### 6. 评分 `grade()`

```
每道题: answer == 标准答案 且 flag == "OK" → 正确
       否则 → 错题
       flag 为 UNCERTAIN / MULTI / UNANSWERED → 需复核
score = round(正确数 / 总题数 × 100)
```

### 模板标定算法 (`template_calibrator.py`)

#### 圆圈模式

1. **HoughCircles 多参数尝试**：`param2 = [25, 20, 15]`，遇 ≥ 期望数 × 60% 即停止
2. 动态半径估算：`minRadius = max(8, min_dim×0.006)`，`maxRadius = max(15, min_dim×0.025)`
3. `medianBlur + GaussianBlur` 去噪后输入 Hough 梯度法
4. 过滤：半径偏离中位数 50% 以上者丢弃，太靠边缘者丢弃

#### 方框模式

1. 跳过 HoughCircles，直接 `RETR_LIST` 轮廓检测
2. `Otsu 二值化 → 闭运算连接边框 → findContours`
3. 过滤：宽高比 0.55~1.45，`extent`（面积/外接矩形）0.10~1.2，排除边缘

#### 通用后处理

**1D K-Means 聚类**（纯 NumPy 实现，零外部依赖）：

```
分位数初始化 k 个中心 → 迭代：
  分配: label[i] = argmin |x[i] - center|
  更新: center[j] = mean(x[label == j])
  收敛 or 30 轮 → 停止
```

**列聚类**：对候选的 `cx` 做 K-Means → 4 个列中心（A/B/C/D）

**行距估算**：对每列候选按 `cy` 排序 → 相邻 cy 差值 → 筛选合理范围 → 取中位数作为 `row_step`

**打分搜索最佳 `y_start`**：

```
候选 y_start ∈ {过滤后候选 cy | cy < img_h × 0.4}
step ∈ {row_step × [0.96, 0.98, 1.00, 1.02, 1.04]}
评估: score = matched × 1000 - total_distance
      其中 matched = 网格点匹配成功数，total_distance = 候选到理论点距离和
取最高分 → 输出 20 行 × 4 列网格
```

**最大间距法去离群**：y 排序后找最大相邻间距 → 切分为上下两组 → 保留较大组（去除标题栏/页脚杂散圆）

### 成绩导出 (`exporter.py`)

```
pandas.DataFrame(rows) → 按 EXPORT_COLUMNS 排序
  → .to_excel(save_path, engine="openpyxl")    # .xlsx
  → .to_csv(save_path, encoding="utf-8-sig")   # .csv （BOM 防中文乱码）
```

### 路径管理 (`app_paths.py`)

| 场景 | 路径来源 |
|------|----------|
| 普通运行 | `os.path.dirname(os.path.dirname(__file__))` → 项目根目录 |
| PyInstaller 打包 | `sys._MEIPASS`（临时解压目录） |
| 用户数据 | Windows: `%APPDATA%/omr_pyqt_grader/`，其他: `~/.omr_pyqt_grader/` |
| 模板配置 profile | `{appdata}/template_profiles/{profile_id}/template_config.json` + `template.png` |
| 图片加载 | `np.fromfile + cv2.imdecode`（兼容中文路径，替代 `cv2.imread`） |

## 项目结构

```
omr_pyqt_grader/
├── main.py                        # 程序入口
├── requirements.txt               # Python 依赖
├── .gitignore                     # Git 排除规则
├── README.md                      # 本文件
├── config/
│   └── template_config.json       # 默认演示配置（800×1100，10 题 A-D）
├── assets/
│   └── template.png               # 默认演示模板图片
├── omr_grader/                    # 核心包
│   ├── __init__.py
│   ├── answer_parser.py           # 标准答案字符串解析（"ACDB" → {1:"A", 2:"C", 3:"D", 4:"B"}）
│   ├── app_paths.py               # 路径管理 + settings 持久化 + profile 管理
│   ├── exporter.py                # Excel/CSV 导出（pandas + openpyxl）
│   ├── omr_core.py                # OMR 核心识别与评分算法
│   ├── template_calibrator.py     # 半自动模板标定器
│   └── ui_main.py                 # PyQt5 主界面 + 模板标定对话框 + 模板编辑器
└── docs/                          # 开发文档
    ├── 第一阶段开发.md
    ├── 第二阶段开发.md
    ├── 第三阶段.md
    └── 打包发布说明.md
```

## 模板配置 JSON 格式

```json
{
  "profile_name": "高三英语 20 题 A-D",
  "template": { "width": 1240, "height": 1754 },
  "option_shape": "circle",
  "option_labels": ["A", "B", "C", "D"],
  "question_count": 20,
  "corner_markers": {
    "top_left": [0, 0], "top_right": [1240, 0],
    "bottom_left": [0, 1754], "bottom_right": [1240, 1754]
  },
  "questions": [
    {
      "id": 1,
      "options": {
        "A": { "x": 260, "y": 160, "w": 40, "h": 40 },
        "B": { "x": 320, "y": 160, "w": 40, "h": 40 },
        "C": { "x": 380, "y": 160, "w": 40, "h": 40 },
        "D": { "x": 440, "y": 160, "w": 40, "h": 40 }
      }
    }
  ]
}
```

`option_shape` 为 `"circle"`（圆圈选项）或 `"square"`（方框选项），旧版 JSON 不包含此字段时默认视为 `"circle"`。

## 打包为 exe

```bash
# onedir 模式（推荐）
pyinstaller --onedir --name OMRGrader --noconsole main.py

# onefile 模式
pyinstaller --onefile --name OMRGrader --noconsole main.py
```

> 打包产物通过 GitHub Releases 分发，不提交到源码仓库。详见 [`docs/打包发布说明.md`](docs/打包发布说明.md)。

## 技术栈

| 组件 | 库 | 用途 |
|------|------|------|
| GUI | PyQt5 ≥ 5.15 | 主界面、对话框、表格、信号/槽 |
| 图像处理 | OpenCV ≥ 4.5 | 灰度化、二值化、HoughCircles、透视变换、形态学操作 |
| 数值计算 | NumPy ≥ 1.19 | 数组运算、K-Means 聚类、百分位数 |
| 数据导出 | pandas ≥ 1.5 + openpyxl ≥ 3.1 | Excel/CSV 写入 |
| 打包 | PyInstaller | 生成独立 exe |

## License

GPL-3.0
