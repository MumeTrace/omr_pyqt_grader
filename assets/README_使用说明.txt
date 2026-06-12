# OMR 测试图片说明

生成时间：2026-06-12 03:43:19

## 模板配置

- 模板图片：blank_template_abcd_10q.png
- 配置文件：template_config_abcd_10q.json
- 尺寸：800 x 1100
- 题目数：10
- 选项：A/B/C/D

## 标准答案

标准答案字符串：

ACDBABCDAC

对应：
1:A
2:C
3:D
4:B
5:A
6:B
7:C
8:D
9:A
10:C

## 图片列表

1. blank_template_abcd_10q.png
   - 空白标准答题卡模板。
   - 可用于“上传/更换标准模板”。

2. teacher_answer_ACDBABCDAC.png
   - 老师标准答案卡。
   - 当前阶段如果还没做答案卡自动识别，可暂时不用。

3. student_01_full_correct_expected_100.png
   - 全部正确。
   - 预期得分：100。

4. student_02_two_wrong_expected_80.png
   - 第 4 题、第 8 题错误。
   - 预期得分：80。

5. student_03_blank_multi_wrong_expected_70_review.png
   - 第 3 题未涂。
   - 第 6 题多涂 B/C。
   - 第 9 题错误。
   - 预期得分：70。
   - 第 3、6 题应进入需复核或异常列表，具体取决于当前代码的 flag 处理。

6. student_04_perspective_expected_80_maybe.png
   - 基于 student_02 做了轻微透视变形。
   - 用于测试透视校正鲁棒性。
   - 如果识别失败，不一定代表算法错误，说明当前定位/校正还需要增强。

## 使用建议

1. 先把 template_config_abcd_10q.json 复制为项目中的 config/template_config.json，或者通过模板配置管理导入。
2. 上传 blank_template_abcd_10q.png 作为标准模板。
3. 手动输入标准答案：ACDBABCDAC。
4. 分别上传 student_*.png 进行单张或批量阅卷。
5. 批量阅卷后测试 Excel / CSV 导出。
