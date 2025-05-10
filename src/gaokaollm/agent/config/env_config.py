"""
环境配置管理模块，用于控制应用程序使用生产环境还是测试环境
"""

class EnvConfig:
    """全局环境配置类"""
    
    # 默认使用生产环境
    _use_test_env = False
    
    @classmethod
    def use_test_environment(cls, enabled=True):
        """
        设置是否使用测试环境
        
        Args:
            enabled (bool): 是否启用测试环境
        """
        cls._use_test_env = enabled
        print(f"{'测试' if enabled else '生产'}环境已激活")
    
    @classmethod
    def is_test_environment(cls):
        """
        检查是否使用测试环境
        
        Returns:
            bool: 是否使用测试环境
        """
        return cls._use_test_env