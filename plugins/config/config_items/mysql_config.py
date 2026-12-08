from threading import Lock

from plugins.config.config_reader import Config_Reader
from plugins.logger.logger_util import config_logger


class Mysql_Conf(object):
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
            self.__host = Config_Reader().get_value("mysql", 'host')
            self.__port = Config_Reader().get_value("mysql", 'port')
            self.__user = Config_Reader().get_value("mysql", 'user')
            self.__password = Config_Reader().get_value("mysql", 'password')
            self.__database = Config_Reader().get_value("mysql", "database")

            # 日志记录
            config_logger.info(f"mysql config: host:{self.__host}")
            config_logger.info(f"mysql config: port:{self.__port}")
            config_logger.info(f"mysql config: user:{self.__user}")
            config_logger.info(f"mysql config: password:{self.__password}")
            config_logger.info(f"mysql config: database:{self.__database}")

    @property
    def get_host(self):
        return self.__host

    @property
    def get_port(self):
        return self.__port

    @property
    def get_database(self):
        return self.__database

    @property
    def get_user(self):
        return self.__user

    @property
    def get_password(self):
        return self.__password


if __name__ == '__main__':
    Mysql_Conf()
