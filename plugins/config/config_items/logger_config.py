from threading import Lock

from plugins.config.config_reader import Config_Reader


class Logger_Conf(object):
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

            # logger文件存放文件夹
            self.__logger_root_dir = Config_Reader().get_value("logger", 'logger_root_dir')

            # 标记是否为开发环境
            self.__debug_flag = True if Config_Reader().get_value("logger", 'debug_env').upper() == "TRUE" else False

    @property
    def get_logger_root_dir(self):
        return self.__logger_root_dir

    @property
    def get_debug_flag(self):
        return self.__debug_flag
