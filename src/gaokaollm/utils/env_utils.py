"""
环境工具函数，提供便捷的环境操作方法
"""

from src.gaokaollm.agent.config.env_config import EnvConfig

def activate_test_environment():
    """启用测试环境"""
    EnvConfig.use_test_environment(True)
    
def activate_production_environment():
    """启用生产环境"""
    EnvConfig.use_test_environment(False)
    
def is_test_environment():
    """检查是否为测试环境"""
    return EnvConfig.is_test_environment()