from threading import Lock

from plugins.config.config_reader import Config_Reader
from plugins.logger.logger_util import config_logger


class Redis_Conf(object):
    __init_flag = None
    __instance = None
    lock = Lock()

    def __new__(cls, *args, **kwargs):
        if cls.__instance:  # 如果已经有单例了就不再去抢锁，避免IO等待
            return cls.__instance

        with cls.lock:  # 即未初始化单例
            cls.__instance = super().__new__(cls)
        return cls.__instance

    def __init__(self):
        if not self.__init_flag:
            self.__init_flag = True

            # redis 连接参数
            self.__host = Config_Reader().get_value("redis", 'host')
            self.__port = Config_Reader().get_value("redis", 'port')
            self.__password = Config_Reader().get_value("redis", 'password')
            self.__db = Config_Reader().get_value("redis", "db")

            # 日志记录
            config_logger.info(f"redis config: host:{self.__host}")
            config_logger.info(f"redis config: port:{self.__port}")
            config_logger.info(f"redis config: password:{self.__password}")
            config_logger.info(f"redis config: db:{self.__db}")

            # 后端消息队列标志位
            self.__backend_receive_list = Config_Reader().get_value("redis", "backend_receive_list")
            config_logger.info(f"redis config: backend_receive_list:{self.__backend_receive_list}")

            # 存储实际设计方案json文件
            self.__design_json_str_prefix = Config_Reader().get_value("redis", "design_json_str_prefix")
            config_logger.info(f"redis config: design_json_str_prefix:{self.__design_json_str_prefix}")

            # 过滤信息前缀
            self.__module_infos_prefix = Config_Reader().get_value("redis", "module_infos_prefix")
            config_logger.info(f"redis config: module_infos_prefix:{self.__module_infos_prefix}")

            # 连接错误信息记录set
            self.__conn_error_set = Config_Reader().get_value("redis", "conn_error_set")
            config_logger.info(f"redis config: conn_error_set:{self.__conn_error_set}")

            # 转发生产原理图zip的队列
            self.__sch_produce_list = Config_Reader().get_value("redis", "sch_produce_list")
            config_logger.info(f"redis config: sch_produce_list:{self.__sch_produce_list}")

            # 驱动记录错误计算的结果, set前缀
            self.__driver_error_set = Config_Reader().get_value("redis", "driver_error_set")
            config_logger.info(f"redis config: driver_error_set:{self.__driver_error_set}")

            # 记录成品设计方案过滤信息, set前缀
            self.__design_filter_set_pre = Config_Reader().get_value("redis", "design_filter_set_pre")
            config_logger.info(f"redis config: design_filter_set_pre:{self.__design_filter_set_pre}")

    @property
    def get_host(self):
        return self.__host

    @property
    def get_port(self):
        return self.__port

    @property
    def get_password(self):
        return self.__password

    @property
    def get_db(self):
        return self.__db

    @property
    def get_backend_receive_list(self):
        return self.__backend_receive_list

    @property
    def get_design_json_str_prefix(self):
        return self.__design_json_str_prefix

    @property
    def get_module_infos_prefix(self):
        return self.__module_infos_prefix

    @property
    def get_conn_error_set(self):
        return self.__conn_error_set

    @property
    def get_sch_produce_list(self):
        return self.__sch_produce_list

    @property
    def get_driver_error_set(self):
        return self.__driver_error_set

    @property
    def get_design_filter_set_pre(self):
        return self.__design_filter_set_pre

if __name__ == '__main__':
    Redis_Conf()
