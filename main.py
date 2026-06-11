# 文件路径: omr_pyqt_grader/main.py（入口）
# 功能: 程序入口

import sys
import os

# 确保工作目录为项目根目录（处理双击运行或快捷方式启动的情况）
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from PyQt5.QtWidgets import QApplication
from omr_grader.ui_main import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("答题卡自动阅卷系统")

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
