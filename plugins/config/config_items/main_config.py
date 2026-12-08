from threading import Lock

from plugins.config.config_reader import Config_Reader
from plugins.logger.logger_util import config_logger


class Main_Conf(object):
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
            self.__pool_size = int(Config_Reader().get_value("main", 'pool_size'))
            config_logger.info(f"main config: pool_size:{self.__pool_size}")

            # 任务队列大小
            self.__queue_size = int(Config_Reader().get_value("main", 'queue_size'))
            config_logger.info(f"main config: queue_size:{self.__queue_size}")

    @property
    def get_pool_size(self):
        return self.__pool_size

    @property
    def get_queue_size(self):
        return self.__queue_size


if __name__ == '__main__':
    Main_Conf()
