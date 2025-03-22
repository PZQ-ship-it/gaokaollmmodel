from FlagEmbedding import BGEM3FlagModel
from langchain_core.embeddings import Embeddings
from src.gaokaollm.agent.config.settings import BGE_M3_PATH
import asyncio
import concurrent.futures
import time
import logging

logger = logging.getLogger(__name__)

# 现有的同步嵌入类
class CustomEmbeddings(Embeddings):
    _model = None  # 类变量保存单例
    
    @property
    def model(self):
        if CustomEmbeddings._model is None:
            CustomEmbeddings._model = BGEM3FlagModel(BGE_M3_PATH)
        return CustomEmbeddings._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.encode(text)

    def encode(self, input):
        output = self.model.encode(
            input,
            batch_size=12,
            max_length=8192,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False
        )
        dense_embeddings = output['dense_vecs']
        dense_embeddings = dense_embeddings.tolist()
        return dense_embeddings

    def decode(self, vectors: list[list[float]]) -> list[str]:
        output = self.model.decode(vectors)
        return output['texts']

# 异步嵌入类
class AsyncCustomEmbeddings:
    """支持异步操作的嵌入类，使用线程池避免阻塞主线程"""
    
    def __init__(self, max_workers=2):
        """初始化异步嵌入类
        
        Args:
            max_workers: 线程池中的最大工作线程数
        """
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        # 共享单个模型实例，避免多次加载
        self.embeddings = CustomEmbeddings()
        
    async def embed_query_async(self, text: str) -> list[float]:
        """异步嵌入单个查询"""
        loop = asyncio.get_event_loop()
        start_time = time.time()
        try:
            # 在线程池中运行同步嵌入方法
            result = await loop.run_in_executor(
                self.executor,
                self.embeddings.embed_query,
                text
            )
            logger.debug(f"异步嵌入计算完成，耗时: {time.time() - start_time:.3f}秒")
            return result
        except Exception as e:
            logger.error(f"异步嵌入计算失败: {e}")
            raise
            
    async def embed_documents_async(self, texts: list[str]) -> list[list[float]]:
        """异步嵌入多个文档"""
        loop = asyncio.get_event_loop()
        start_time = time.time()
        try:
            # 在线程池中运行同步嵌入方法
            result = await loop.run_in_executor(
                self.executor,
                self.embeddings.embed_documents,
                texts
            )
            logger.debug(f"异步批量嵌入计算完成 ({len(texts)}条)，耗时: {time.time() - start_time:.3f}秒")
            return result
        except Exception as e:
            logger.error(f"异步批量嵌入计算失败: {e}")
            raise
    
    def close(self):
        """关闭线程池"""
        self.executor.shutdown(wait=False)


# 单例模式，确保只有一个异步嵌入实例
_async_embeddings_instance = None

def get_async_embeddings():
    """获取全局AsyncCustomEmbeddings实例"""
    global _async_embeddings_instance
    if _async_embeddings_instance is None:
        _async_embeddings_instance = AsyncCustomEmbeddings()
    return _async_embeddings_instance