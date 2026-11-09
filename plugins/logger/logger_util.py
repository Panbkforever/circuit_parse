import logging
import os
import sys
from datetime import datetime

from plugins.logger import LOGGER_ROOT_DIR, LOGGER_DEBUG_FLAG, _logging

"""
基础模块使用日志
"""
# 读取conf文件日志
config_logger = _logging(filename=f'{LOGGER_ROOT_DIR}/config.log',
                         level=logging.DEBUG if LOGGER_DEBUG_FLAG else logging.INFO)

# redis操作记录用
redis_logger = _logging(filename=f'{LOGGER_ROOT_DIR}/redis.log',
                        level=logging.DEBUG if LOGGER_DEBUG_FLAG else logging.INFO)

# mysql 操作记录用
mysql_logger = _logging(filename=f'{LOGGER_ROOT_DIR}/mysql.log',
                        level=logging.DEBUG if LOGGER_DEBUG_FLAG else logging.INFO)

# requests 请求模块操作记录用
requests_logger = _logging(filename=f'{LOGGER_ROOT_DIR}/requests.log',
                           level=logging.DEBUG if LOGGER_DEBUG_FLAG else logging.INFO)

"""
主线程监听日志, 鉴于可能存在错误的任务信息, 该日志保留
"""
# 实际主进程监听, 任务list监听, 任务工厂创建信息
main_logger = _logging(filename=f'{LOGGER_ROOT_DIR}/main.log',
                       level=logging.DEBUG if LOGGER_DEBUG_FLAG else logging.INFO)

"""
二分图连接模块日志
"""
dc_conn_logger = _logging(filename=f'{LOGGER_ROOT_DIR}/dc_conn.log',
                          level=logging.DEBUG if LOGGER_DEBUG_FLAG else logging.INFO)

"""
两个主要业务任务
拆分为logger生成器, 在任务主流程中记录情况
"""


# 记录 席娜处 请求设计方案的任务运行状态
# 单一主控设计任务的总体运行状态日志生成器
def get_design_logger(task_id):
    os.makedirs(f'{LOGGER_ROOT_DIR}/design', exist_ok=True)
    return _logging(filename=f'{LOGGER_ROOT_DIR}/design/{task_id}_{datetime.now().strftime("%Y_%m_%d_%H_%M_%S")}.log',
                    level=logging.DEBUG if LOGGER_DEBUG_FLAG else logging.INFO)


# 记录每一个设计任务主流程的计算情况
def get_mainProcess_logger(chat_id, chat_detail_id):
    os.makedirs(f'{LOGGER_ROOT_DIR}/main_process', exist_ok=True)
    return _logging(
        filename=f'{LOGGER_ROOT_DIR}/main_process/{chat_id}_{chat_detail_id}_{datetime.now().strftime("%Y_%m_%d_%H_%M_%S")}.log',
        level=logging.DEBUG if LOGGER_DEBUG_FLAG else logging.INFO)


# 简易查看输入输出的日志装饰器
def logger_wrapper(logger):
    def wrapper(func):
        def inner(*args, **kwargs):
            f_back = sys._getframe().f_back
            try:
                ret = func(*args, **kwargs)
                logger.debug(f"{func} {f_back.f_code.co_filename} {func.__name__} args:{args}|{kwargs} ->{ret}")
                return ret
            except Exception as e:
                logger.error(f"{func} {f_back.f_code.co_filename} {func.__name__} args:{args}|{kwargs} error!!!")
                logger.exception(e)

        return inner

    return wrapper
