import sys
import os
import time
import unittest
import logging
import json
import multiprocessing
import redis
        

# 获取项目根目录
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.gaokaollm.agent.rag.mixrag.database_redis import RedisAccessor, RedisDatabase, worker_calculate_embeddings
from src.gaokaollm.model.embedding_model import CustomEmbeddings
from src.gaokaollm.agent.config.settings import REDIS_HOST, REDIS_PORT, REDIS_PASSWORD

# 设置日志
logging.basicConfig(level=logging.DEBUG, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TestAsyncEmbeddings(unittest.TestCase):
    
    def setUp(self):
        """测试准备：创建测试用户ID和测试数据"""
        self.test_uid = f"test_embed_{int(time.time())}"
        self.redis_accessor = RedisAccessor(self.test_uid)
        
        # 清理可能的旧数据
        self.redis_accessor.clear_embeddings()
        
        # 准备测试数据
        self.test_texts = [
            ("test_query_1", "清华大学", 1.0),
            ("test_query_2", "计算机科学", 1.5),
            ("test_query_3", "人工智能", 2.0)
        ]
    
    def tearDown(self):
        """测试清理：删除测试数据"""
        self.redis_accessor.clear_embeddings()
    
    def test_direct_embedding_calculation(self):
        """测试1：直接计算向量嵌入（非异步）"""
        logger.info("开始测试直接计算向量嵌入")
        
        start_time = time.time()
        
        # 直接使用CustomEmbeddings计算向量
        embeddings_model = CustomEmbeddings()
        for field, text, weight in self.test_texts:
            vector = embeddings_model.embed_query(text)
            logger.info(f"直接计算向量: {field}, text={text}, 向量维度={len(vector)}")
        
        duration = time.time() - start_time
        logger.info(f"直接计算向量完成，耗时: {duration:.2f}秒")
        
        # 验证计算时间在合理范围内
        self.assertLess(duration, 5.0, "直接计算向量耗时过长")
    
    # 修改同步测试函数，约在第70行
    
    def test_sync_worker_function(self):
        """测试2：同步测试worker函数"""
        logger.info("开始测试同步worker函数")
        
        start_time = time.time()
        
        # 直接调用worker函数，传递任务列表而不是队列
        worker_calculate_embeddings(self.test_uid, self.test_texts)
        
        duration = time.time() - start_time
        logger.info(f"同步worker函数执行完成，耗时: {duration:.2f}秒")
        
        # 检查结果
        status = self.redis_accessor.check_embedding_status()
        self.assertEqual(status, "completed", f"计算状态错误: {status}")
        
        # 获取结果并验证
        embeddings = self.redis_accessor.get_embeddings()
        self.assertEqual(len(embeddings), len(self.test_texts), 
                        f"嵌入结果数量不匹配: {len(embeddings)} != {len(self.test_texts)}")
        
        logger.info(f"成功获取到 {len(embeddings)} 个向量")
    
    # 在test_async_embedding_calculation函数中
    
    def test_async_embedding_calculation(self):
        """测试3：测试异步向量计算"""
        logger.info("开始测试异步向量计算")
        
        start_time = time.time()
        
        # 先清除可能的旧数据
        self.redis_accessor.clear_embeddings()
        
        # 启动向量计算
        self.redis_accessor.start_async_embedding_calculation(self.test_texts)
        
        # 监控状态变化
        status_log = []
        max_wait = 15  # 等待15秒
        wait_time = 0
        interval = 0.2
        
        while wait_time < max_wait:
            status = self.redis_accessor.check_embedding_status()
            status_log.append((wait_time, status))
            logger.info(f"等待 {wait_time:.1f}秒, 状态: {status}")
            
            # 创建监控连接检查实际存储情况
            r_diag = redis.StrictRedis(
                host=REDIS_HOST, 
                port=REDIS_PORT, 
                password=REDIS_PASSWORD, 
                decode_responses=True
            )
            
            # 检查Redis中的嵌入向量键
            key_count = r_diag.hlen(f"{self.test_uid}_embeddings")
            logger.info(f"当前存储的向量键数量: {key_count}")
            
            if status == "completed" and key_count == len(self.test_texts):
                logger.info("计算完全完成")
                break
                
            time.sleep(interval)
            wait_time += interval
        
        # 获取结果
        embeddings = self.redis_accessor.get_embeddings()
        duration = time.time() - start_time
        
        logger.info(f"异步计算完成，耗时: {duration:.2f}秒，状态: {status}")
        logger.info(f"状态变化: {status_log}")
        logger.info(f"获取到 {len(embeddings)} 个向量结果")
        
        # 列出结果中的文本，帮助调试
        if embeddings:
            logger.info("向量结果中的文本:")
            for i, (text, weight, _) in enumerate(embeddings):
                logger.info(f"  {i+1}. {text} (权重: {weight})")
        
        # 验证结果
        self.assertEqual(len(embeddings), len(self.test_texts), 
                         f"嵌入结果数量不匹配: {len(embeddings)} != {len(self.test_texts)}")

    def test_async_timeout_diagnostics(self):
        """测试4：诊断异步超时问题"""
        logger.info("开始诊断异步超时问题")
        
        # 准备更多测试文本以模拟复杂场景
        complex_texts = self.test_texts + [
            ("test_long_1", "这是一段较长的文本用于测试向量计算性能，包含多个句子和词语以增加计算复杂度。", 1.0),
            ("test_long_2", "清华大学是中国著名的高等学府，位于北京市海淀区，创建于1911年。", 1.2)
        ]
        
        # 记录函数开始时间
        start_time = time.time()
        
        # 启动异步向量计算
        self.redis_accessor.start_async_embedding_calculation(complex_texts)
        
        # 详细监控进程状态
        status_log = []
        redis_keys_log = []
        max_wait = 15  # 增加等待时间
        wait_time = 0
        interval = 0.5
        
        # 创建Redis连接用于诊断
        r_diag = redis.StrictRedis(
            host=REDIS_HOST, 
            port=REDIS_PORT, 
            password=REDIS_PASSWORD, 
            decode_responses=True
        )
        
        while wait_time < max_wait:
            status = self.redis_accessor.check_embedding_status()
            status_log.append((wait_time, status))
            
            # 检查Redis中的嵌入向量键
            embedding_keys = r_diag.hkeys(f"{self.test_uid}_embeddings")
            redis_keys_log.append((wait_time, status, len(embedding_keys)))
            
            logger.info(f"等待 {wait_time:.1f}秒, 状态: {status}, 已存储向量键: {len(embedding_keys)}")
            
            if status == "completed" and len(embedding_keys) == len(complex_texts):
                logger.info("计算完全完成")
                break
                
            time.sleep(interval)
            wait_time += interval
        
        # 尝试获取结果，即使超时
        embeddings = self.redis_accessor.get_embeddings()
        duration = time.time() - start_time
        
        logger.info(f"诊断完成，耗时: {duration:.2f}秒")
        logger.info(f"状态变化: {status_log}")
        logger.info(f"Redis键变化: {redis_keys_log}")
        logger.info(f"获取到 {len(embeddings)} 个向量结果，应有 {len(complex_texts)} 个")
        
        # 诊断输出
        if len(embeddings) < len(complex_texts):
            logger.error("可能问题: 向量计算未完全完成")
            # 检查哪些文本未被处理
            found_fields = [item[0] for item in embeddings]
            missing = [task[0] for task in complex_texts if task[0] not in found_fields]
            logger.error(f"未处理的字段: {missing}")
        
        if status != "completed":
            logger.error(f"可能问题: 计算状态未标记为完成 (当前: {status})")
        
        # 验证基本功能 - 即使出现问题，至少应该有部分结果
        self.assertGreater(len(embeddings), 0, "未获取到任何向量结果")

def run_test():
    unittest.main()

if __name__ == "__main__":
    run_test()