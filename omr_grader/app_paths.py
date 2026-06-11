# 文件路径: omr_pyqt_grader/omr_grader/app_paths.py
# 功能: 统一管理应用路径，兼容普通 Python 运行与 PyInstaller 打包

import json
import os
import shutil
import sys


def resource_path(relative_path: str) -> str:
    """获取资源文件绝对路径，兼容 PyInstaller 打包。

    PyInstaller 打包后，资源文件解压到 sys._MEIPASS 临时目录。
    普通运行时，本文件位于 omr_grader/ 子目录，base_path 需返回项目根目录。
    """
    if getattr(sys, "frozen", False):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)


def get_app_data_dir() -> str:
    """获取用户数据目录。

    Windows 优先使用 %APPDATA%/omr_pyqt_grader，
    若 APPDATA 环境变量不存在，使用用户 home 目录下的 .omr_pyqt_grader。
    """
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        return os.path.join(appdata, "omr_pyqt_grader")
    home = os.path.expanduser("~")
    return os.path.join(home, ".omr_pyqt_grader")


def get_settings_path() -> str:
    """获取 settings.json 完整路径。"""
    return os.path.join(get_app_data_dir(), "settings.json")


# ---------- 默认设置 ----------

_DEFAULT_SETTINGS = {
    "template_image_path": "",
    "answer_card_image_path": "",
    "template_user_deleted": False,
    "valid_options": ["A", "B", "C", "D"],
    "current_template_profile_id": "",
}


def load_settings() -> dict:
    """加载 settings.json。

    - 文件不存在       → 返回默认设置
    - JSON 损坏        → 返回默认设置
    - 字段缺失         → 用默认值补全（包括 valid_options 合法性校验）
    - 绝不抛出异常
    """
    path = get_settings_path()
    if not os.path.exists(path):
        return dict(_DEFAULT_SETTINGS)

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, IOError, UnicodeDecodeError):
        return dict(_DEFAULT_SETTINGS)

    if not isinstance(data, dict):
        return dict(_DEFAULT_SETTINGS)

    result = dict(_DEFAULT_SETTINGS)
    for key in _DEFAULT_SETTINGS:
        if key in data:
            result[key] = data[key]

    # 校验 valid_options 合法性
    vo = result.get("valid_options")
    if not isinstance(vo, list) or len(vo) < 2:
        result["valid_options"] = list(_DEFAULT_SETTINGS["valid_options"])
    else:
        cleaned = []
        seen = set()
        for item in vo:
            ch = str(item).strip().upper()
            if len(ch) == 1 and "A" <= ch <= "Z" and ch not in seen:
                cleaned.append(ch)
                seen.add(ch)
        if len(cleaned) >= 2:
            result["valid_options"] = cleaned
        else:
            result["valid_options"] = list(_DEFAULT_SETTINGS["valid_options"])

    return result


def save_settings(settings: dict) -> None:
    """保存 settings.json，自动创建父目录。"""
    app_dir = get_app_data_dir()
    os.makedirs(app_dir, exist_ok=True)
    path = get_settings_path()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)


# ---------- 模板配置 Profile 管理 ----------

def get_template_profiles_dir() -> str:
    """获取模板配置存储根目录。"""
    return os.path.join(get_app_data_dir(), "template_profiles")


def get_template_profile_dir(profile_id: str) -> str:
    """获取指定模板配置目录。"""
    return os.path.join(get_template_profiles_dir(), profile_id)


def get_template_profile_image_path(profile_id: str) -> str:
    """获取指定模板配置的模板图片路径。"""
    return os.path.join(get_template_profile_dir(profile_id), "template.png")


def get_template_profile_config_path(profile_id: str) -> str:
    """获取指定模板配置的 JSON 配置文件路径。"""
    return os.path.join(get_template_profile_dir(profile_id), "template_config.json")


def list_template_profiles() -> list:
    """列出所有合法的模板配置。

    只返回包含 template_config.json 的有效配置目录。
    每个 profile 返回 dict: {id, name, config_path, image_path}

    不扫描无关目录。
    """
    profiles_dir = get_template_profiles_dir()
    if not os.path.isdir(profiles_dir):
        return []

    profiles = []
    try:
        for entry in os.listdir(profiles_dir):
            profile_dir = os.path.join(profiles_dir, entry)
            if not os.path.isdir(profile_dir):
                continue
            config_path = get_template_profile_config_path(entry)
            if not os.path.isfile(config_path):
                continue
            # 尝试读取名称
            name = entry
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                name = cfg.get("profile_name", entry)
            except Exception:
                pass
            profiles.append({
                "id": entry,
                "name": name,
                "config_path": config_path,
                "image_path": get_template_profile_image_path(entry),
            })
    except OSError:
        return []

    return profiles


def delete_template_profile(profile_id: str) -> None:
    """删除指定模板配置目录（递归删除）。"""
    profile_dir = get_template_profile_dir(profile_id)
    if os.path.isdir(profile_dir):
        shutil.rmtree(profile_dir, ignore_errors=True)


# ---------- 各类型图片路径 ----------

def get_builtin_template_path() -> str:
    """获取内置 assets/template.png 路径（兼容 PyInstaller）。"""
    return resource_path(os.path.join("assets", "template.png"))


def get_user_template_path() -> str:
    """获取用户上传的标准模板图片路径。"""
    return os.path.join(get_app_data_dir(), "templates", "current_template.png")


def get_user_answer_card_path() -> str:
    """获取用户上传的老师标准答案卡图片路径。"""
    return os.path.join(get_app_data_dir(), "answer_cards", "current_answer_card.png")


def get_user_student_path() -> str:
    """获取学生答题卡图片路径（如需复制到用户目录时使用）。"""
    return os.path.join(get_app_data_dir(), "students", "current_student.png")


# ---------- 安全文件操作 ----------

def safe_copy_image(src_path: str, dst_path: str) -> None:
    """安全复制图片文件。

    - 自动创建目标目录
    - 目标已存在则覆盖
    - 使用二进制读写确保中文路径兼容
    """
    dst_dir = os.path.dirname(dst_path)
    os.makedirs(dst_dir, exist_ok=True)
    with open(src_path, "rb") as f_src:
        data = f_src.read()
    with open(dst_path, "wb") as f_dst:
        f_dst.write(data)


def safe_delete_file(path: str) -> None:
    """安全删除文件。文件不存在时不报错。"""
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass
