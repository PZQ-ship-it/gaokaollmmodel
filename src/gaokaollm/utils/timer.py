import time
from functools import wraps
import asyncio
import inspect
from typing import Dict, List, Callable, Any, Optional, Union
import statistics

class Timer:
    """
    计时工具类，用于测量函数执行时间并收集统计数据
    """
    
    def __init__(self):
        self.records = {}  # 格式: {函数名: [时间记录列表]}
        
    def reset(self):
        """重置所有计时记录"""
        self.records = {}
        
    def record(self, func_name: str, elapsed_time: float):
        """记录单次执行时间"""
        if func_name not in self.records:
            self.records[func_name] = []
        self.records[func_name].append(elapsed_time)
    
    def get_stats(self, func_name: Optional[str] = None) -> Dict:
        """获取时间统计信息"""
        if func_name:
            if func_name not in self.records:
                return {"error": f"No records for {func_name}"}
            times = self.records[func_name]
            return self._calculate_stats(func_name, times)
        
        # 返回所有函数的统计信息
        result = {}
        for name, times in self.records.items():
            result[name] = self._calculate_stats(name, times)
        
        # 添加总计信息
        result["_summary_"] = {
            "total_functions": len(self.records),
            "total_calls": sum(len(times) for times in self.records.values()),
            "total_time": sum(sum(times) for times in self.records.values()),
        }
        
        return result
    
    def _calculate_stats(self, name: str, times: List[float]) -> Dict:
        """计算单个函数的统计数据"""
        if not times:
            return {"calls": 0}
        
        return {
            "calls": len(times),
            "total": sum(times),
            "avg": statistics.mean(times),
            "min": min(times),
            "max": max(times),
            "median": statistics.median(times),
            "std_dev": statistics.stdev(times) if len(times) > 1 else 0
        }
    
    def print_report(self):
        """打印统计报告"""
        stats = self.get_stats()
        summary = stats.pop("_summary_", {})
        
        print("\n===== 性能测试报告 =====")
        print(f"总函数数: {summary.get('total_functions', 0)}")
        print(f"总调用次数: {summary.get('total_calls', 0)}")
        print(f"总耗时: {summary.get('total_time', 0):.4f} 秒")
        print("\n--- 详细函数统计 ---")
        
        # 按总时间排序
        sorted_stats = sorted(
            [(name, data) for name, data in stats.items()],
            key=lambda x: x[1].get('total', 0),
            reverse=True
        )
        
        for name, data in sorted_stats:
            print(f"\n函数: {name}")
            print(f"  调用次数: {data.get('calls', 0)}")
            print(f"  总时间: {data.get('total', 0):.4f} 秒")
            print(f"  平均时间: {data.get('avg', 0):.4f} 秒")
            print(f"  最短时间: {data.get('min', 0):.4f} 秒")
            print(f"  最长时间: {data.get('max', 0):.4f} 秒")
            print(f"  中位数时间: {data.get('median', 0):.4f} 秒")
            print(f"  标准差: {data.get('std_dev', 0):.4f} 秒")

    def time_this(self, custom_name=None):
        """
        装饰器：测量函数执行时间并记录
        
        参数:
            custom_name: 自定义记录名称，默认使用函数名
        """
        def decorator(func):
            # 处理同步函数
            @wraps(func)
            def wrapper(*args, **kwargs):
                func_name = custom_name or func.__qualname__
                start_time = time.time()
                try:
                    result = func(*args, **kwargs)
                    return result
                finally:
                    elapsed_time = time.time() - start_time
                    self.record(func_name, elapsed_time)
            
            # 处理异步函数
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                func_name = custom_name or func.__qualname__
                start_time = time.time()
                try:
                    result = await func(*args, **kwargs)
                    return result
                finally:
                    elapsed_time = time.time() - start_time
                    self.record(func_name, elapsed_time)
            
            # 根据函数类型返回对应的装饰后的函数
            if inspect.iscoroutinefunction(func):
                return async_wrapper
            return wrapper
        
        return decorator

    def time_block(self, name: str):
        """
        上下文管理器：测量代码块执行时间
        
        用法:
            with timer.time_block("操作名称"):
                # 要测量的代码
        """
        class TimerContext:
            def __init__(self, timer, block_name):
                self.timer = timer
                self.block_name = block_name
                
            def __enter__(self):
                self.start_time = time.time()
                return self
                
            def __exit__(self, exc_type, exc_val, exc_tb):
                elapsed_time = time.time() - self.start_time
                self.timer.record(self.block_name, elapsed_time)
                
        return TimerContext(self, name)


# 全局计时器实例
global_timer = Timer()

# 便捷函数装饰器
def time_this(custom_name=None):
    return global_timer.time_this(custom_name)

# 便捷上下文管理器函数
def time_block(name: str):
    return global_timer.time_block(name)