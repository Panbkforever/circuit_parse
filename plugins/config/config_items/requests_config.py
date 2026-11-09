from threading import Lock

from plugins.config.config_reader import Config_Reader
from plugins.logger.logger_util import config_logger


class Requests_Conf(object):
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

            self.__addChatDesignPlan = Config_Reader().get_value("requests", 'addChatDesignPlan')
            config_logger.info(f"requests config: addChatDesignPlan:{self.__addChatDesignPlan}")

    @property
    def get_addChatDesignPlan(self):
        return self.__addChatDesignPlan


if __name__ == '__main__':
    Requests_Conf()
