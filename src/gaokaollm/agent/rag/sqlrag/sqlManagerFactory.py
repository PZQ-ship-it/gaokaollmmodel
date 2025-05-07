from src.gaokaollm.agent.rag.sqlrag.sqlManager import SqlManager
from src.gaokaollm.agent.rag.sqlrag.test_sqlManager import TestSqlManager

class SqlManagerFactory:
    """SQL管理器工厂，用于根据环境选择合适的SQL管理器"""
    
    @staticmethod
    def get_sql_manager(use_test_env: bool = False):
        """
        获取SQL管理器实例
        
        Args:
            use_test_env: 是否使用测试环境
            
        Returns:
            SqlManager或TestSqlManager类
        """
        if use_test_env:
            return TestSqlManager
        else:
            return SqlManager