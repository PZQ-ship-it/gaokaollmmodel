import asyncio
import time
import unittest
import multiprocessing
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import os
import sys

# 测试用的简单向量化函数
def simple_vectorize(text):
    """模拟向量化计算，返回固定长度的向量"""
    # 模拟一些CPU计算
    time.sleep(0.1)
    # 返回一个简单的向量 (64维)
    return [float(ord(c) % 10) for c in text.ljust(64, ' ')][:64]

def process_pool_compute(text_or_texts, is_query=False):
    """在进程池中运行的向量计算函数"""
    process_id = os.getpid()
    print(f"进程 {process_id} 开始计算向量...")
    
    if is_query:
        # 计算单个查询向量
        result = simple_vectorize(text_or_texts)
    else:
        # 计算多个文档向量
        result = [simple_vectorize(text) for text in text_or_texts]
        
    print(f"进程 {process_id} 完成向量计算")
    return result

class ProcessPoolEmbeddings:
    """使用进程池的嵌入类，用于测试"""
    
    def __init__(self, max_workers=None):
        if max_workers is None:
            max_workers = multiprocessing.cpu_count() - 1 or 1
        
        self.process_executor = ProcessPoolExecutor(max_workers=max_workers)
        self.max_workers = max_workers
        print(f"创建测试用进程池，进程数: {max_workers}")
    
    async def embed_query_async(self, text: str) -> list[float]:
        """异步嵌入单个查询"""
        loop = asyncio.get_event_loop()
        start_time = time.time()
        
        # 在进程池中运行向量计算
        result = await loop.run_in_executor(
            self.process_executor,
            process_pool_compute,
            text, 
            True  # is_query=True
        )
        
        print(f"异步嵌入计算完成，耗时: {time.time() - start_time:.3f}秒")
        return result
    
    async def embed_documents_async(self, texts: list[str]) -> list[list[float]]:
        """异步嵌入多个文档"""
        loop = asyncio.get_event_loop()
        start_time = time.time()
        
        # 在进程池中运行向量计算
        result = await loop.run_in_executor(
            self.process_executor,
            process_pool_compute,
            texts,
            False  # is_query=False
        )
        
        print(f"异步批量嵌入计算完成 ({len(texts)}条)，耗时: {time.time() - start_time:.3f}秒")
        return result
    
    def close(self):
        """关闭进程池"""
        self.process_executor.shutdown(wait=True)


class TestProcessPoolEmbeddings(unittest.TestCase):
    """测试进程池嵌入功能"""
    
    def setUp(self):
        # 测试数据
        self.test_texts = [
            "高考是中国重要的考试",
            "这是第二个测试句子",
            "向量化是一种重要的NLP技术",
            "多进程可以绕过GIL限制",
            "进程池可以提高并行效率"
        ]
        self.test_query = "如何提高高考成绩"
    
    def test_process_pool_embedding(self):
        """测试进程池嵌入模型的基本功能"""
        embeddings = ProcessPoolEmbeddings(max_workers=2)
        
        try:
            # 计算单个查询向量
            start_time = time.time()
            query_vector = asyncio.run(embeddings.embed_query_async(self.test_query))
            query_time = time.time() - start_time
            
            # 计算多个文档向量
            start_time = time.time()
            doc_vectors = asyncio.run(embeddings.embed_documents_async(self.test_texts))
            docs_time = time.time() - start_time
            
            print(f"\n进程池嵌入 - 查询向量计算时间: {query_time:.3f}秒")
            print(f"进程池嵌入 - 文档向量计算时间 ({len(self.test_texts)}个): {docs_time:.3f}秒")
            
            # 验证结果
            self.assertIsInstance(query_vector, list)
            self.assertIsInstance(doc_vectors, list)
            self.assertEqual(len(doc_vectors), len(self.test_texts))
            
            # 测试向量维度是否正确
            vector_length = len(query_vector)
            self.assertEqual(vector_length, 64, "向量长度应为64")
            
            for vector in doc_vectors:
                self.assertEqual(len(vector), vector_length, "所有向量维度应该一致")
        
        finally:
            # 确保关闭进程池
            embeddings.close()
    
    def test_parallel_processing(self):
        """测试并行处理多个文档的效率"""
        # 创建更大的测试数据集
        large_texts = self.test_texts * 5  # 25个文本
        
        embeddings = ProcessPoolEmbeddings(max_workers=4)
        
        try:
            # 测量批量处理时间
            start_time = time.time()
            vectors = asyncio.run(embeddings.embed_documents_async(large_texts))
            batch_time = time.time() - start_time
            
            print(f"\n进程池批量嵌入 - {len(large_texts)}个文本: {batch_time:.3f}秒")
            
            # 测量顺序处理时间
            start_time = time.time()
            individual_vectors = []
            for text in large_texts[:5]:  # 只测试部分文本以节省时间
                result = asyncio.run(embeddings.embed_query_async(text))
                individual_vectors.append(result)
            sequential_time = time.time() - start_time * (len(large_texts) / 5)  # 估算完整处理时间
            
            print(f"进程池顺序嵌入 - 估算{len(large_texts)}个文本: {sequential_time:.3f}秒")
            if batch_time > 0:
                print(f"批量/顺序处理速度比: {sequential_time/batch_time:.2f}x")
            
            # 验证结果数量正确
            self.assertEqual(len(vectors), len(large_texts))
            self.assertEqual(len(individual_vectors), 5)
        
        finally:
            # 确保关闭进程池
            embeddings.close()


if __name__ == "__main__":
    print(f"Python {sys.version}")
    print(f"运行测试：进程池向量化 (PID: {os.getpid()})")
    unittest.main()