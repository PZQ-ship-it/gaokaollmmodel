import redis
import logging
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from src.gaokaollm.agent.config.settings import (
    REDIS_HOST, REDIS_PORT, REDIS_PASSWORD,
    TEST_REDIS_HOST, TEST_REDIS_PORT, TEST_REDIS_PASSWORD
)
from src.gaokaollm.model.embedding_model import CustomEmbeddings
from src.gaokaollm.agent.rag.mixrag.database_redis import RedisDatabase, RedisAccessor

# 配置日志记录
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# 使用测试环境专用的线程池
test_embedding_executor = ThreadPoolExecutor(max_workers=2)

def test_worker_calculate_embeddings(uid, tasks):
    """为测试环境设计的后台工作进程，计算嵌入向量并存入用户Redis键"""
    try:  
        # 测试环境Redis连接设置
        r_text = redis.StrictRedis(
            host=TEST_REDIS_HOST, 
            port=TEST_REDIS_PORT, 
            password=TEST_REDIS_PASSWORD, 
            decode_responses=True  # 文本模式
        )
        
        # 测试环境的状态键名
        status_key = f"{uid}_embedding_status"
        
        print(f"[TestWorker] 进程启动: UID={uid}, 任务数={len(tasks)}, 连接到测试Redis: {TEST_REDIS_HOST}:{TEST_REDIS_PORT}")
        
        try:
            # 设置状态为处理中
            r_text.hset(status_key, "status", "processing")
            
            # 如果没有任务，直接完成
            if not tasks:
                r_text.hset(status_key, "status", "completed")
                r_text.hset(status_key, "message", "No tasks")
                print(f"[TestWorker] {uid} 没有任务，完成")
                return
            
            # 获取用户Redis键
            user_key = f"llm:generate:user:msg:{uid}"
            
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


class TestRedisDatabase:
    """使用不同端口的测试环境Redis数据库类"""
    
    def __init__(self):
        """初始化测试环境的Redis连接"""
        self.client = redis.StrictRedis(
            host=TEST_REDIS_HOST, 
            port=TEST_REDIS_PORT, 
            password=TEST_REDIS_PASSWORD, 
            decode_responses=True
        )
        logger.debug(f"初始化测试环境Redis数据库，连接: {TEST_REDIS_HOST}:{TEST_REDIS_PORT}")

    def generate_key(self, uid: str) -> str:
        """
        生成Redis键，格式为：llm:generate:user:msg:<uid>
        和生产环境相同，但存储在不同的Redis实例中
        """
        if not uid:
            raise ValueError("UID 不能为空")
        logger.debug(f"生成测试环境键，uid: {uid}")
        return f"llm:generate:user:msg:{uid}"

    def create_key(self, uid: str, data: dict) -> bool:
        """
        创建指定格式的键值对
        """
        key = self.generate_key(uid)
        complete_data = {
            "province_id": str(data.get("province_id", "")),
            "elective_subjects": (
                ", ".join(data.get("elective_subjects", []))
                if isinstance(data.get("elective_subjects", []), list)
                else str(data.get("elective_subjects", ""))
            ),
            "score": str(data.get("score", "")),
            "update_time": str(data.get("update_time", "")),  
            "school": str(data.get("school", "")),
            "major": str(data.get("major", "")),
            "year": str(data.get("year", "")),
            "preferences": str(data.get("preferences", ""))
        }
        return self.client.hmset(key, complete_data)

    def update_key(self, uid: str, update_data: dict) -> bool:
        """更新指定 Redis 键的字段信息"""
        key = self.generate_key(uid)
        if self.client.exists(key):
            for field, value in update_data.items():
                if value is not None and value != "":
                    if field == "elective_subjects":
                        if isinstance(value, list):
                            new_value = ", ".join(value)
                        elif isinstance(value, str):
                            new_value = value
                        else:
                            new_value = str(value)
                    else:
                        new_value = str(value)
                    self.client.hset(key, field, new_value)
            return True
        else:
            return self.create_key(uid, update_data)

    def get_key(self, uid: str) -> dict:
        """返回指定 Redis 键的值"""
        key = self.generate_key(uid)
        if self.client.exists(key):
            return self.client.hgetall(key)
        return {}

    def reset_value(self, uid: str) -> bool:
        """重置键的所有值为空"""
        key = self.generate_key(uid)
        if self.client.exists(key):
            fields = self.client.hkeys(key)
            empty_data = {field: "" for field in fields}
            return self.client.hmset(key, empty_data)
        return False


class TestRedisAccessor:
    """使用不同端口的测试环境Redis访问器类"""
    
    def __init__(self, uid: str):
        """初始化测试环境的Redis访问器"""
        self.uid = uid
        self.redis_db = TestRedisDatabase()
        
        # 二进制模式Redis连接，用于存储向量
        self.r = redis.StrictRedis(
            host=TEST_REDIS_HOST, 
            port=TEST_REDIS_PORT, 
            password=TEST_REDIS_PASSWORD, 
            decode_responses=False
        )
        
        # 文本模式Redis连接，用于存储状态
        self.r_text = redis.StrictRedis(
            host=TEST_REDIS_HOST, 
            port=TEST_REDIS_PORT, 
            password=TEST_REDIS_PASSWORD, 
            decode_responses=True
        )
        
        logger.debug(f"初始化测试环境Redis访问器，uid: {uid}, 连接: {TEST_REDIS_HOST}:{TEST_REDIS_PORT}")

    def get_field(self, field: str) -> str:
        """获取指定字段值"""
        data = self.redis_db.get_key(self.uid)
        return data.get(field, "")

    def update_field(self, field: str, value: str) -> None:
        """更新指定字段值"""
        self.redis_db.update_key(self.uid, {field: value})
        
    def get_all_fields(self) -> dict:
        """获取所有字段的值"""
        return self.redis_db.get_key(self.uid)
    
    def update_multiple_fields(self, fields_dict: dict) -> None:
        """更新多个字段的值"""
        self.redis_db.update_key(self.uid, fields_dict)
    
    def start_async_embedding_calculation(self, tasks):
        """使用线程池启动异步向量计算"""
        if not tasks:
            self.r_text.hset(f"{self.uid}_embedding_status", "status", "completed")
            return True
        
        # 初始化状态
        self.r_text.hset(f"{self.uid}_embedding_status", "status", "pending")
        
        # 使用线程池提交任务
        future = test_embedding_executor.submit(test_worker_calculate_embeddings, self.uid, tasks)
        return True
    
    def check_embedding_status(self):
        """检查向量计算状态"""
        status = self.r_text.hget(f"{self.uid}_embedding_status", "status")
        return status or "unknown"
    
    def get_embeddings(self):
        """从测试环境用户键获取计算好的向量嵌入"""
        # 检查状态并等待完成
        max_wait = 10  # 等待10秒
        wait_time = 0
        interval = 0.1 # 每次等待时间
        
        print(f"[TestGetEmbed] 用户 {self.uid} 开始检查向量计算状态")
        
        while wait_time < max_wait:
            status = self.check_embedding_status()
            
            if status == "completed":
                print(f"[TestGetEmbed] 用户 {self.uid} 向量计算已完成，用时 {wait_time:.1f} 秒")
                break
            elif status == "failed":
                print(f"[TestGetEmbed] 用户 {self.uid} 向量计算失败")
                return []
            elif status == "unknown":
                print(f"[TestGetEmbed] 用户 {self.uid} 未发现向量计算任务")
                return []
            
            # 每秒打印一次等待信息
            if wait_time == 0 or wait_time % 1 < interval:
                print(f"[TestGetEmbed] 用户 {self.uid} 正在等待向量计算完成... ({wait_time:.1f}/{max_wait}秒, 状态: {status})")
            
            time.sleep(interval)
            wait_time += interval
        
        # 获取用户键中的embeddings字段
        embeddings_data = []
        try:
            # 获取用户键
            key = self.redis_db.generate_key(self.uid)
            
            # 获取embeddings字段
            embeddings_json = self.r_text.hget(key, "embeddings")
            
            if not embeddings_json:
                print(f"[TestGetEmbed] 用户 {self.uid} 未找到嵌入向量数据")
                return []
            
            # 解析JSON数据
            all_embeddings = json.loads(embeddings_json)
            
            for emb in all_embeddings:
                try:
                    embeddings_data.append((emb["text"], emb["weight"], emb["vector"]))
                except Exception as e:
                    print(f"[TestGetEmbed] 用户 {self.uid} 解析嵌入向量时出错: {e}")
            
            print(f"[TestGetEmbed] 用户 {self.uid} 成功获取 {len(embeddings_data)} 个向量")
            
        except Exception as e:
            print(f"[TestGetEmbed] 用户 {self.uid} 获取向量数据失败: {e}")
            import traceback
            traceback.print_exc()
        
        return embeddings_data
    
    def clear_embeddings(self):
        """清除存储的嵌入向量"""
        # 清除用户键中的embeddings字段
        key = self.redis_db.generate_key(self.uid)
        self.r_text.hdel(key, "embeddings")
        
        # 清除状态键
        self.r_text.delete(f"{self.uid}_embedding_status")
    
    def _ensure_vector_validity(self, vector_list):
        """确保向量有效，如果不是则返回空"""
        if not vector_list:
            return []
            
        valid_vectors = []
        for vector, weight in vector_list:
            # 检查向量是否为有效的浮点数列表
            if isinstance(vector, list) and len(vector) > 0 and all(isinstance(x, (int, float)) for x in vector):
                valid_vectors.append((vector, weight))
            else:
                print(f"警告: 跳过无效向量，类型={type(vector)}")
        
        return valid_vectors