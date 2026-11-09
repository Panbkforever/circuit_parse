from threading import Lock
import configparser

from plugins.config import INI_PATH


class Config_Reader(object):
    __instance = None
    lock = Lock()

    def __new__(cls, *args, **kwargs):
        if cls.__instance:  # 如果已经有单例了就不再去抢锁，避免IO等待
            return cls.__instance

        with cls.lock:  # 即未初始化单例
            cls.__instance = super().__new__(cls)
        return cls.__instance

    def __init__(self):
        self.__cfp = configparser.ConfigParser()
        self.__cfp.read(INI_PATH, encoding='utf-8')

    def get_value(self, title, key):
        '''
        从配置文件中读取属性值
        :param title: 子标题, str
        :param key: 键名, str
        :return:
        '''
        return self.__cfp.get(title, key)


if __name__ == '__main__':
    result = Config_Reader().get_value('logger', 'logger_root_dir')
    print(result)
