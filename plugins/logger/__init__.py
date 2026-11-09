import os
import logging
from logging import handlers

from plugins.config.config_items.logger_config import Logger_Conf

# 读取配置信息
# 日志文件根目录
LOGGER_ROOT_DIR = Logger_Conf().get_logger_root_dir

# 读取日志等级
# 是否为debug环境
LOGGER_DEBUG_FLAG = Logger_Conf().get_debug_flag

# 创建根目录 logs 文件夹
os.makedirs(LOGGER_ROOT_DIR, exist_ok=True)


# logger初始化定义函数
def _logging(**kwargs):
    # 参数初始化, 从动态参数字典获取
    level = kwargs.pop('level', None)
    filename = kwargs.pop('filename', None)
    datefmt = kwargs.pop('datefmt', None)
    format = kwargs.pop('format', None)

    if level is None:
        level = logging.DEBUG
    if filename is None:
        filename = 'default.log'
    if datefmt is None:
        datefmt = '%Y-%m-%d %H:%M:%S'
    if format is None:
        format = '%(asctime)s | [%(filename)10s]--[%(module)10s]--[%(lineno)4s] | %(levelname)8s : %(message)s'

    # 初始化log
    log = logging.getLogger(filename)
    format_str = logging.Formatter(format, datefmt)

    # 屏幕输出流
    sh = logging.StreamHandler()
    sh.setFormatter(format_str)
    sh.setLevel(level)

    # 文件输出流
    # backupCount 保存日志的数量，过期自动删除
    # when 按什么日期格式切分
    th = handlers.TimedRotatingFileHandler(filename=filename, when='D', backupCount=3, encoding='utf-8')
    th.setFormatter(format_str)
    th.setLevel(logging.INFO)

    # 添加Handler
    log.addHandler(th)
    log.addHandler(sh)
    log.setLevel(level)

    return log
