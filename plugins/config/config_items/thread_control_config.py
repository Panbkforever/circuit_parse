from threading import Lock

from plugins.config.config_reader import Config_Reader
from plugins.logger.logger_util import config_logger


class Thread_Pool_Conf(object):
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

            # 线程池大小
            self.__pool_size = int(Config_Reader().get_value("thread_control", 'pool_size'))
            config_logger.info(f"thread control config: pool_size:{self.__pool_size}")

            # 超时开关控制, bool
            self.__enable_timeout = False if Config_Reader().get_value("thread_control",
                                                                       'enable_timeout').upper() == 'FALSE' else True
            config_logger.info(f"thread control config: enable_timeout:{self.__enable_timeout}")

            # 超时时间设置, 单位s
            self.__timeout = int(Config_Reader().get_value("thread_control", 'timeout'))
            config_logger.info(f"thread control config: timeout:{self.__timeout}")

    @property
    def get_pool_size(self):
        return self.__pool_size

    @property
    def get_enable_timeout(self):
        return self.__enable_timeout

    @property
    def get_timeout(self):
        return self.__timeout


if __name__ == '__main__':
    Thread_Pool_Conf()
