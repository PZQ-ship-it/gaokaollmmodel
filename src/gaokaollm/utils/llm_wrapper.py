from typing import Dict, List, Any, Optional, Union
from langchain_core.language_models import BaseLLM, BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, BaseMessage
from langchain_core.outputs import Generation, ChatGeneration, LLMResult
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
import time
import asyncio
import json
import os

from src.gaokaollm.utils.timer import global_timer, time_this, time_block

class LLMWrapper:
    """
    LLM基础包装类，提供计时和日志功能
    """
    def __init__(self, model_name: str, model_type: str = "local"):
        """
        初始化LLM包装器
        
        参数:
            model_name: 模型名称
            model_type: 模型类型 (local/api)
        """
        self.model_name = model_name
        self.model_type = model_type
        self.llm = None  # 将在子类中初始化
        
    @time_this()
    def invoke(self, prompt: Union[str, List[BaseMessage]], **kwargs) -> str:
        """
        同步调用LLM，并记录时间
        
        参数:
            prompt: 字符串提示或消息列表
            **kwargs: 传递给底层模型的其他参数
            
        返回:
            模型生成的文本
        """
        if not self.llm:
            raise ValueError("模型未初始化")
            
        # 记录调用信息
        call_info = {
            "model": self.model_name,
            "type": self.model_type,
            "time": time.time()
        }
        
        # 调用模型
        try:
            if isinstance(prompt, str):
                messages = [HumanMessage(content=prompt)]
            else:
                messages = prompt
                
            response = self.llm.invoke(messages, **kwargs)
            return response.content
        except Exception as e:
            print(f"模型调用出错: {e}")
            raise
    
    @time_this()
    async def ainvoke(self, prompt: Union[str, List[BaseMessage]], **kwargs) -> str:
        """
        异步调用LLM，并记录时间
        
        参数:
            prompt: 字符串提示或消息列表
            **kwargs: 传递给底层模型的其他参数
            
        返回:
            模型生成的文本
        """
        if not self.llm:
            raise ValueError("模型未初始化")
            
        # 调用模型
        try:
            if isinstance(prompt, str):
                messages = [HumanMessage(content=prompt)]
            else:
                messages = prompt
                
            response = await self.llm.ainvoke(messages, **kwargs)
            return response.content
        except Exception as e:
            print(f"异步模型调用出错: {e}")
            raise


class OllamaWrapper(LLMWrapper):
    """
    Ollama本地模型包装类
    """
    def __init__(self, model_name: str, **kwargs):
        """
        初始化Ollama模型包装器
        
        参数:
            model_name: Ollama模型名称 (如 "qwen2.5:7b", "deepseek-r1:14b")
            **kwargs: 传递给ChatOllama的其他参数
        """
        super().__init__(model_name, "local")
        self.llm = ChatOllama(
            model=model_name,
            **kwargs
        )


class OpenAIWrapper(LLMWrapper):
    """
    OpenAI API模型包装类
    """
    def __init__(self, model_name: str, api_base: str, api_key: str, **kwargs):
        """
        初始化OpenAI API模型包装器
        
        参数:
            model_name: API模型名称 (如 "qwen-turbo")
            api_base: API基础URL
            api_key: API密钥
            **kwargs: 传递给ChatOpenAI的其他参数
        """
        super().__init__(model_name, "api")
        self.llm = ChatOpenAI(
            model_name=model_name,
            openai_api_base=api_base,
            openai_api_key=api_key,
            **kwargs
        )


class ModelManager:
    """
    模型管理器类，用于创建和管理多个模型实例
    """
    def __init__(self):
        self.models = {}
    
    def add_ollama_model(self, name: str, model_name: str, **kwargs):
        """
        添加Ollama模型
        
        参数:
            name: 模型的引用名
            model_name: Ollama模型名称
            **kwargs: 其他模型参数
        """
        self.models[name] = OllamaWrapper(model_name, **kwargs)
        return self.models[name]
    
    def add_openai_model(self, name: str, model_name: str, api_base: str, api_key: str, **kwargs):
        """
        添加OpenAI API模型
        
        参数:
            name: 模型的引用名
            model_name: API模型名称
            api_base: API基础URL
            api_key: API密钥
            **kwargs: 其他模型参数
        """
        self.models[name] = OpenAIWrapper(model_name, api_base, api_key, **kwargs)
        return self.models[name]
    
    def get_model(self, name: str) -> Optional[LLMWrapper]:
        """
        获取指定名称的模型
        
        参数:
            name: 模型引用名
            
        返回:
            找到的模型实例，如果不存在则返回None
        """
        return self.models.get(name)
    
    def run_benchmark(self, prompts: List[str], model_names: Optional[List[str]] = None):
        """
        对指定模型运行基准测试
        
        参数:
            prompts: 测试提示列表
            model_names: 要测试的模型名称列表，默认测试所有已添加模型
        """
        if model_names is None:
            model_names = list(self.models.keys())
            
        # 重置计时器
        global_timer.reset()
        
        # 运行测试
        for model_name in model_names:
            model = self.models.get(model_name)
            if not model:
                print(f"找不到模型: {model_name}")
                continue
                
            print(f"\n正在测试模型: {model_name} ({model.model_name})")
            for i, prompt in enumerate(prompts):
                try:
                    with time_block(f"{model_name}_total_time"):
                        response = model.invoke(prompt)
                    print(f"  提示 {i+1}/{len(prompts)} 完成")
                except Exception as e:
                    print(f"  提示 {i+1}/{len(prompts)} 出错: {e}")
        
        # 打印报告
        global_timer.print_report()
        
    async def run_async_benchmark(self, prompts: List[str], model_names: Optional[List[str]] = None):
        """
        异步运行基准测试
        
        参数:
            prompts: 测试提示列表
            model_names: 要测试的模型名称列表，默认测试所有已添加模型
        """
        if model_names is None:
            model_names = list(self.models.keys())
            
        # 重置计时器
        global_timer.reset()
        
        # 运行测试
        for model_name in model_names:
            model = self.models.get(model_name)
            if not model:
                print(f"找不到模型: {model_name}")
                continue
                
            print(f"\n正在测试模型: {model_name} ({model.model_name})")
            for i, prompt in enumerate(prompts):
                try:
                    with time_block(f"{model_name}_total_time"):
                        response = await model.ainvoke(prompt)
                    print(f"  提示 {i+1}/{len(prompts)} 完成")
                except Exception as e:
                    print(f"  提示 {i+1}/{len(prompts)} 出错: {e}")
        
        # 打印报告
        global_timer.print_report()


# 全局模型管理器实例
model_manager = ModelManager()