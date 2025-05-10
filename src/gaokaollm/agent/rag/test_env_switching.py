"""
测试环境一键切换模块
"""

from src.gaokaollm.agent.config.env_config import EnvConfig
import logging

logger = logging.getLogger(__name__)

def switch_to_test_environment():
    """
    切换到测试环境，激活所有测试数据库连接
    """
    EnvConfig.use_test_environment(True)
    logger.info("已激活测试环境 - 所有数据库连接将使用测试配置")
    logger.info("Redis: 端口6380, MySQL: gaokao_llm_test 数据库")
    return True

def switch_to_production_environment():
    """
    切换到生产环境，激活所有生产数据库连接
    """
    EnvConfig.use_test_environment(False)
    logger.info("已激活生产环境 - 所有数据库连接将使用生产配置")
    logger.info("Redis: 端口6379, MySQL: gaokao_llm 数据库")
    return True

def get_current_environment():
    """
    获取当前使用的环境
    
    Returns:
        str: 当前环境名称 ('测试环境' 或 '生产环境')
    """
    return "测试环境" if EnvConfig.is_test_environment() else "生产环境"