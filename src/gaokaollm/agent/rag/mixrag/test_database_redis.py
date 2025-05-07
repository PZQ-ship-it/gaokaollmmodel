import redis
import logging
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from src.gaokaollm.agent.config.settings import REDIS_HOST, REDIS_PORT, REDIS_PASSWORD
from src.gaokaollm.model.embedding_model import CustomEmbeddings
from src.gaokaollm.agent.rag.mixrag.database_redis import RedisDatabase, RedisAccessor

# 配置日志记录
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# 测试环境前缀
TEST_KEY_PREFIX = "test:"

# 使用与原始代码相同的线程池
test_embedding_executor = ThreadPoolExecutor(max_workers=2)

def test_worker_calculate_embeddings(uid, tasks):
    """为测试环境设计的后台工作进程，计算嵌入向量并存入用户Redis键"""
    try:  
        # Redis连接设置
        r_text = redis.StrictRedis(
            host=REDIS_HOST, port=REDIS_PORT, password=REDIS_PASSWORD, 
            decode_responses=True  # 文本模式
        )
        
        # 测试环境的状态键名
        status_key = f"{TEST_KEY_PREFIX}{uid}_embedding_status"
        
        print(f"[TestWorker] 进程启动: UID={uid}, 任务数={len(tasks)}")
        
        try:
            # 设置状态为处理中
            r_text.hset(status_key, "status", "processing")
            
            # 如果没有任务，直接完成
            if not tasks:
                r_text.hset(status_key, "status", "completed")
                r_text.hset(status_key, "message", "No tasks")
                print(f"[TestWorker] {uid} 没有任务，完成")
                return
            
            # 获取用户测试环境Redis键
            user_key = f"{TEST_KEY_PREFIX}llm:generate:user:msg:{uid}"
            
            # 使用共享的CustomEmbeddings实例
            embeddings = CustomEmbeddings()
            
            # 准备所有向量的容器
            all_embeddings = []
            
            # 处理每个任务
            success_count = 0
            for i, (field, text, weight) in enumerate(tasks):
                try:
                    print(f"[TestWorker] {uid} 计算向量 {i+1}/{len(tasks)}: {field} = '{text}'")
                    
                    # 执行向量计算
                    vector = embeddings.embed_query(text)
                    
                    # 确保向量是普通列表
                    if hasattr(vector, 'tolist'):
                        vector_list = vector.tolist()
                    else:
                        vector_list = list(vector)
                    
                    print(f"[TestWorker] {uid} 计算完成: {field}, 向量维度={len(vector_list)}")
                    
                    # 添加到容器
                    all_embeddings.append({
                        "field": field,
                        "text": text,
                        "weight": weight,
                        "vector": [float(x) for x in vector_list]  # 确保是JSON兼容的浮点数
                    })
                    
                    success_count += 1
                    
                except Exception as e:
                    print(f"[TestWorker] {uid} 处理任务 {i+1}/{len(tasks)} 出错: {e}")
                    traceback.print_exc()
            
            # 将所有嵌入向量作为JSON字符串存储到用户键中的'embeddings'字段
            if all_embeddings:
                embeddings_json = json.dumps(all_embeddings)
                r_text.hset(user_key, "embeddings", embeddings_json)
                
                # 更新状态
                r_text.hset(status_key, "status", "completed")
                r_text.hset(status_key, "message", f"Completed {success_count}/{len(tasks)} tasks")
                r_text.hset(status_key, "count", str(success_count))
                print(f"[TestWorker] {uid} 完成所有任务: {success_count}/{len(tasks)} 个向量成功")
            else:
                r_text.hset(status_key, "status", "failed")
                r_text.hset(status_key, "message", "No vectors stored")
                print(f"[TestWorker] {uid} 任务失败: 未存储任何向量")
            
        except Exception as e:
            # 记录错误状态
            r_text.hset(status_key, "status", "failed")
            r_text.hset(status_key, "error", str(e))
            print(f"[TestWorker] {uid} 处理过程中出错: {e}")
            traceback.print_exc()
            
    except Exception as e:
        print(f"[TestWorker] {uid} 初始化过程中出错: {e}")
        traceback.print_exc()


class TestRedisDatabase(RedisDatabase):
    """通过键名前缀区分的测试环境Redis数据库类"""
    
    def __init__(self):
        """初始化与生产环境相同的Redis连接，但使用不同的键名前缀"""
        super().__init__()  # 调用父类初始化
        logger.debug(f"初始化测试环境Redis数据库，前缀: {TEST_KEY_PREFIX}")

    def generate_key(self, uid: str) -> str:
        """
        生成测试环境的Redis键，格式为：test:llm:generate:user:msg:<uid>
        """
        if not uid:
            raise ValueError("UID 不能为空")
        logger.debug(f"生成测试环境键，uid: {uid}")
        return f"{TEST_KEY_PREFIX}llm:generate:user:msg:{uid}"


class TestRedisAccessor(RedisAccessor):
    """通过键名前缀区分的测试环境Redis访问器类"""
    
    def __init__(self, uid: str):
        """初始化测试环境的Redis访问器"""
        # 不调用父类初始化，而是自己重新实现
        self.uid = uid
        self.redis_db = TestRedisDatabase()  # 使用测试环境专用的数据库类
        
        # 二进制模式Redis连接，用于存储向量（与父类相同）
        self.r = redis.StrictRedis(
            host=REDIS_HOST, 
            port=REDIS_PORT, 
            password=REDIS_PASSWORD, 
            decode_responses=False
        )
        
        # 文本模式Redis连接，用于存储状态（与父类相同）
        self.r_text = redis.StrictRedis(
            host=REDIS_HOST, 
            port=REDIS_PORT, 
            password=REDIS_PASSWORD, 
            decode_responses=True
        )
        
        logger.debug(f"初始化测试环境Redis访问器，uid: {uid}")
    
    def start_async_embedding_calculation(self, tasks):
        """使用测试环境专用的工作者函数启动异步向量计算"""
        if not tasks:
            # 测试环境的状态键名
            self.r_text.hset(f"{TEST_KEY_PREFIX}{self.uid}_embedding_status", "status", "completed")
            return True
        
        # 初始化状态（使用测试前缀）
        self.r_text.hset(f"{TEST_KEY_PREFIX}{self.uid}_embedding_status", "status", "pending")
        
        # 使用线程池提交任务
        future = test_embedding_executor.submit(test_worker_calculate_embeddings, self.uid, tasks)
        return True
    
    def check_embedding_status(self):
        """检查测试环境向量计算状态"""
        # 使用测试前缀
        status = self.r_text.hget(f"{TEST_KEY_PREFIX}{self.uid}_embedding_status", "status")
        return status or "unknown"
    
    def clear_embeddings(self):
        """清除测试环境存储的嵌入向量"""
        # 清除用户键中的embeddings字段
        key = self.redis_db.generate_key(self.uid)  # 已经包含测试前缀
        self.r_text.hdel(key, "embeddings")
        
        # 清除状态键（使用测试前缀）
        self.r_text.delete(f"{TEST_KEY_PREFIX}{self.uid}_embedding_status")