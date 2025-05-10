"""
工厂注册中心，集中管理所有数据库工厂类
"""

from src.gaokaollm.agent.config.env_config import EnvConfig
from src.gaokaollm.agent.rag.sqlrag.sqlManagerFactory import SqlManagerFactory
from src.gaokaollm.agent.rag.mixrag.database_redis_factory import RedisFactory

class FactoryRegistry:
    """
    工厂注册中心，统一获取各种数据库操作实例
    """
    
    @staticmethod
    def get_sql_manager():
        """
        获取当前环境的SQL管理器
        
        Returns:
            SqlManager或TestSqlManager: SQL管理器类
        """
        return SqlManagerFactory.get_sql_manager(EnvConfig.is_test_environment())
    
    @staticmethod
    def get_redis_database():
        """
        获取当前环境的Redis数据库操作类
        
        Returns:
            RedisDatabase或TestRedisDatabase: Redis数据库操作类
        """
        return RedisFactory.get_redis_database()
    
    @staticmethod
    def get_redis_accessor(uid):
        """
        获取当前环境的Redis访问器
        
        Args:
            uid (str): 用户ID
            
        Returns:
            RedisAccessor或TestRedisAccessor: Redis访问器
        """
        return RedisFactory.get_redis_accessor(uid)