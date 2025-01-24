import logging
import os
from datetime import datetime
from typing import Union, Sequence, Tuple

from src.gaokaollm.agent.config.settings import DEFAULT_ENCODING, LOGGING_LEVEL, LOGGING_DIR_PATH
from src.gaokaollm.utils.decorators import singleton

# 定义颜色常量
class Colors:
    RESET = "\033[0m"
    DEBUG = "\033[94m"  # 蓝色
    INFO = "\033[92m"  # 绿色
    WARNING = "\033[93m"  # 黄色
    ERROR = "\033[91m"  # 红色
    CRITICAL = "\033[41m"  # 红底白字


class ColoredFormatter(logging.Formatter):
    def format(self, record):
        log_color = Colors.RESET
        if record.levelname == 'DEBUG':
            log_color = Colors.DEBUG
        elif record.levelname == 'INFO':
            log_color = Colors.INFO
        elif record.levelname == 'WARNING':
            log_color = Colors.WARNING
        elif record.levelname == 'ERROR':
            log_color = Colors.ERROR
        elif record.levelname == 'CRITICAL':
            log_color = Colors.CRITICAL

        # 使用颜色包裹整个输出
        formatted_message = super().format(record)
        return f"{log_color}{formatted_message}{Colors.RESET}"


# 用于日志输出的工具类(单例类)
@singleton
class Logger:
    def __init__(self):
        self.name = 'app_logger'
        self.log_file_path = self.__get_log_file_path(LOGGING_DIR_PATH)

        self.logger = logging.getLogger(self.name)
        self.logger.setLevel(logging.DEBUG)

        fh = logging.FileHandler(self.log_file_path, encoding=DEFAULT_ENCODING)
        fh.setLevel(LOGGING_LEVEL)

        ch = logging.StreamHandler()
        ch.setLevel(LOGGING_LEVEL)

        formatter = ColoredFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)

        self.logger.addHandler(fh)
        self.logger.addHandler(ch)

    def __get_log_file_path(self, log_file_dir_path: str) -> str:
        date: str = str(datetime.now().date()).replace('-', '')
        log_file_name = f'app_logger_{date}.log'

        if not os.path.exists(log_file_dir_path):
            os.makedirs(log_file_dir_path)
        log_file_path = os.path.join(log_file_dir_path, log_file_name)
        return log_file_path

    def debug(self, message):
        self.logger.debug(message)

    def info(self, message):
        self.logger.info(message)

    def warning(self, message):
        self.logger.warning(message)

    def error(
            self,
            message: Union[str, Exception, Tuple]
    ) -> None:
        if isinstance(message, Exception):
            """记录异常信息和堆栈跟踪"""
            self.logger.exception("An exception occurred: %s", message)
        else:
            self.logger.error(message)

    def critical(self, message):
        self.logger.critical(message)
        
logger = Logger()