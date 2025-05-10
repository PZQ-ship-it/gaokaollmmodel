"""
Redis数据库工厂模块，根据环境配置返回对应的Redis操作实例
"""

from src.gaokaollm.agent.config.env_config import EnvConfig
from src.gaokaollm.agent.rag.mixrag.database_redis import RedisDatabase, RedisAccessor
from src.gaokaollm.agent.rag.mixrag.test_database_redis import TestRedisDatabase, TestRedisAccessor

class RedisFactory:
    """Redis工厂类，用于创建环境相关的Redis操作实例"""
    
    @staticmethod
    def get_redis_database():
        """
        获取当前环境的RedisDatabase实例
        
        Returns:
            RedisDatabase或TestRedisDatabase: 当前环境的Redis数据库操作类
        """
        if EnvConfig.is_test_environment():
            return TestRedisDatabase()
        else:
            return RedisDatabase()
    
    @staticmethod
    def get_redis_accessor(uid):
        """
        获取当前环境的RedisAccessor实例
        
        Args:
            uid (str): 用户ID
            
        Returns:
            RedisAccessor或TestRedisAccessor: 当前环境的Redis访问器
        """
        if EnvConfig.is_test_environment():
            return TestRedisAccessor(uid)
        else:
            return RedisAccessor(uid)