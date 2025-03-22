import redis
import logging
import json
import multiprocessing
import time
from functools import partial
import traceback
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from src.gaokaollm.agent.config.settings import REDIS_HOST, REDIS_PORT, REDIS_PASSWORD
from src.gaokaollm.model.embedding_model import CustomEmbeddings

# 配置日志记录
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

embedding_executor = ThreadPoolExecutor(max_workers=2)

# 修改worker_calculate_embeddings函数以使用单一模型实例
def worker_calculate_embeddings(uid, tasks):
    """后台工作进程，计算嵌入向量并存入Redis"""
    try:  
        # Redis连接设置
        r_bin = redis.StrictRedis(
            host=REDIS_HOST, port=REDIS_PORT, password=REDIS_PASSWORD, 
            decode_responses=False  # 二进制模式
        )
        r_text = redis.StrictRedis(
            host=REDIS_HOST, port=REDIS_PORT, password=REDIS_PASSWORD, 
            decode_responses=True  # 文本模式
        )
        
        print(f"[Worker] 进程启动: UID={uid}, 任务数={len(tasks)}, PID={os.getpid()}")
        
        try:
            # 设置状态为处理中
            r_text.hset(f"{uid}_embedding_status", "status", "processing")
            
            # 如果没有任务，直接完成
            if not tasks:
                r_text.hset(f"{uid}_embedding_status", "status", "completed")
                r_text.hset(f"{uid}_embedding_status", "message", "No tasks")
                print(f"[Worker] {uid} 没有任务，完成")
                return
                
            # 清除旧的向量结果
            r_bin.delete(f"{uid}_embeddings")
            
            # 使用共享的CustomEmbeddings实例
            
            embeddings = CustomEmbeddings()
            
            # 添加心跳以确认进程活动
            last_heartbeat = time.time()
            
            # 处理每个任务
            success_count = 0
            for i, (field, text, weight) in enumerate(tasks):
                try:
                    print(f"[Worker] {uid} 计算向量 {i+1}/{len(tasks)}: {field} = '{text}'")
                    
                    # 心跳更新
                    if time.time() - last_heartbeat > 5:
                        r_text.hset(f"{uid}_embedding_status", "heartbeat", str(time.time()))
                        last_heartbeat = time.time()
                    
                    # 执行向量计算
                    vector = embeddings.embed_query(text)
                    
                    # 确保向量是普通列表
                    if hasattr(vector, 'tolist'):
                        vector_list = vector.tolist()
                    else:
                        vector_list = list(vector)
                    
                    print(f"[Worker] {uid} 计算完成: {field}, 向量维度={len(vector_list)}")
                    
                    # 准备数据并序列化
                    data = {
                        "text": text,
                        "weight": weight,
                        "vector": [float(x) for x in vector_list]  # 确保是JSON兼容的浮点数
                    }
                    
                    value = json.dumps(data)
                    
                    # 存储到Redis
                    key = f"{uid}_embeddings"
                    r_bin.hset(key, field, value)
                    
                    # 验证存储结果
                    if r_bin.hexists(key, field):
                        print(f"[Worker] {uid} 成功存储向量 {i+1}/{len(tasks)}: {field}")
                        success_count += 1
                    else:
                        print(f"[Worker] {uid} 存储向量失败 {i+1}/{len(tasks)}: {field}")
                        
                except Exception as e:
                    print(f"[Worker] {uid} 处理任务 {i+1}/{len(tasks)} 出错: {e}")
                    traceback.print_exc()
            
            # 更新完成状态
            embedding_count = r_bin.hlen(f"{uid}_embeddings")
            r_text.hset(f"{uid}_embedding_status", "status", "completed")
            r_text.hset(f"{uid}_embedding_status", "message", f"Completed {success_count}/{len(tasks)} tasks")
            r_text.hset(f"{uid}_embedding_status", "count", str(embedding_count))
            
            print(f"[Worker] {uid} 完成所有任务: {len(tasks)} 个向量")
            print(f"[Worker] {uid} 最终存储了 {embedding_count} 个向量")
            
        except Exception as e:
            # 记录错误状态
            r_text.hset(f"{uid}_embedding_status", "status", "failed")
            r_text.hset(f"{uid}_embedding_status", "error", str(e))
            print(f"[Worker] {uid} 处理过程中出错: {e}")
            traceback.print_exc()
            
    except Exception as e:
        print(f"[Worker] {uid} 初始化过程中出错: {e}")
        traceback.print_exc()

class RedisDatabase:
    def __init__(self):
        self.client = redis.StrictRedis(
            host=REDIS_HOST, 
            port=REDIS_PORT, 
            password=REDIS_PASSWORD, 
            decode_responses=True
        )

    def generate_key(self, uid: str) -> str:
        """
        生成 Redis 键，格式为：llm:generate:user:msg:<uid>
        """
        if not uid:
            raise ValueError("UID 不能为空")
        logger.debug(f"Generating key for uid: {uid}")  # 添加日志记录
        return f"llm:generate:user:msg:{uid}"

    def create_key(self, uid: str, data: dict) -> bool:
        """
        创建指定格式的键值对：
        {
          "province_id": "省份ID",
          "elective_subjects": "选考科目，用逗号隔开，例如：物理, 化学, 生物",
          "score": "分数",
          "update_time": "更新时间",
          "school": "学校名称",
          "major": "专业名称",
          "year": "年份",
          "preferences": "偏好信息"
        }
        如果数据中缺失字段，则默认填充为空字符串。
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
            "major": str(data.get("major", "")),  # 新增专业字段
            "year": str(data.get("year", "")),    # 新增年份字段
            "preferences": str(data.get("preferences", ""))  # 新增偏好信息字段
        }
        return self.client.hmset(key, complete_data)

    def update_key(self, uid: str, update_data: dict) -> bool:
        """
        更新指定 Redis 键的字段信息。
        如果键存在则新建该键值对。
        只有当传入字段对应的 value 不为空时才进行更新，其他情况下保持原值。
        前端允许传入 elective_subjects 字段时，可以是 list 或字符串类型。
        """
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
        """
        返回指定 Redis 键的值（hash），若键不存在则返回空字典。
        """
        key = self.generate_key(uid)
        if self.client.exists(key):
            return self.client.hgetall(key)
        return {}

    def reset_value(self, uid: str) -> bool:
        """
        强制将某个key下的值全部设置为空
        """
        key = self.generate_key(uid)
        if self.client.exists(key):
            fields = self.client.hkeys(key)
            empty_data = {field: "" for field in fields}
            return self.client.hmset(key, empty_data)
        return False
    
class RedisAccessor:
    def __init__(self, uid: str):
        self.uid = uid
        self.redis_db = RedisDatabase()
        self.redis_db = RedisDatabase()
        # 二进制模式Redis连接，用于存储向量
        self.r = redis.StrictRedis(
            host=REDIS_HOST, 
            port=REDIS_PORT, 
            password=REDIS_PASSWORD, 
            decode_responses=False
        )
        # 文本模式Redis连接，用于存储状态
        self.r_text = redis.StrictRedis(
            host=REDIS_HOST, 
            port=REDIS_PORT, 
            password=REDIS_PASSWORD, 
            decode_responses=True
        )

    def get_field(self, field: str) -> str:
        data = self.redis_db.get_key(self.uid)
        return data.get(field, "")

    def update_field(self, field: str, value: str) -> None:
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
        future = embedding_executor.submit(worker_calculate_embeddings, self.uid, tasks)
        return True
    
    def check_embedding_status(self):
        """检查向量计算状态
        
        Returns:
            str: 'pending', 'processing', 'completed' 或 'failed'
        """
        status = self.r_text.hget(f"{self.uid}_embedding_status", "status")
        return status or "unknown"
    
    def get_embeddings(self):
        """获取计算好的向量嵌入
        
        等待向量计算完成，最多等待10秒
        
        Returns:
            list: [(text, weight, vector), ...] 或空列表
        """
        # 检查状态并等待完成
        max_wait = 10  # 等待10秒
        wait_time = 0
        interval = 0.2  # 每次等待时间
        
        print(f"[GetEmbed] 用户 {self.uid} 开始检查向量计算状态")
        
        while wait_time < max_wait:
            status = self.check_embedding_status()
            
            if status == "completed":
                print(f"[GetEmbed] 用户 {self.uid} 向量计算已完成，用时 {wait_time:.1f} 秒")
                break
            elif status == "failed":
                print(f"[GetEmbed] 用户 {self.uid} 向量计算失败")
                return []
            elif status == "unknown":
                print(f"[GetEmbed] 用户 {self.uid} 未发现向量计算任务")
                return []
            
            # 检查进程是否还活着
            global embedding_processes
            if self.uid in embedding_processes:
                process = embedding_processes[self.uid]
                if not process.is_alive():
                    print(f"[GetEmbed] 用户 {self.uid} 向量计算进程已终止，但状态为 {status}")
                    # 检查是否有结果
                    break
            
            # 每秒打印一次等待信息
            if wait_time == 0 or wait_time % 1 < interval:
                print(f"[GetEmbed] 用户 {self.uid} 正在等待向量计算完成... ({wait_time:.1f}/{max_wait}秒, 状态: {status})")
                
                # 如果等待超过5秒，检查结果是否已经存在
                if wait_time > 5:
                    result_count = self.r.hlen(f"{self.uid}_embeddings")
                    if result_count > 0:
                        print(f"[GetEmbed] 用户 {self.uid} 已找到 {result_count} 个向量结果，提前返回")
                        break
            
            time.sleep(interval)
            wait_time += interval
        
        # 尝试获取结果，即使状态不是completed
        embeddings_data = []
        try:
            # 尝试5次获取结果
            for attempt in range(5):
                all_values = self.r.hgetall(f"{self.uid}_embeddings")
                
                if all_values:
                    break
                    
                print(f"[GetEmbed] 用户 {self.uid} 尝试获取结果 (第{attempt+1}次)")
                time.sleep(0.2)
            
            if not all_values:
                print(f"[GetEmbed] 用户 {self.uid} 未找到嵌入向量数据")
                return []
                
            for key, value in all_values.items():
                try:
                    key_str = key.decode('utf-8') if isinstance(key, bytes) else key
                    data = json.loads(value)
                    embeddings_data.append((data["text"], data["weight"], data["vector"]))
                except Exception as e:
                    print(f"[GetEmbed] 用户 {self.uid} 读取嵌入向量时出错: {e}, key={key_str}")
            
            print(f"[GetEmbed] 用户 {self.uid} 成功获取 {len(embeddings_data)} 个向量")
            
        except Exception as e:
            print(f"[GetEmbed] 用户 {self.uid} 获取向量数据失败: {e}")
            import traceback
            traceback.print_exc()
        
        return embeddings_data
    
    def clear_embeddings(self):
        """清除所有存储的嵌入向量"""
        self.r.delete(f"{self.uid}_embeddings")
        self.r_text.delete(f"{self.uid}_embedding_status")

# 示例使用（测试用，可根据需要删除）
if __name__ == "__main__":
    db = RedisDatabase()
    test_uid = "test"
    test_data = {
        "province_id": "",
        "elective_subjects": "",
        "score": "",
        "school": "",
        "major": "",
        "year": "",
        "preferences": ""
    }
    # 创建键值对
    db.create_key(test_uid, test_data)
    # 输出键值对内容
    print(db.get_key(test_uid))
    # 更新示例：更新province_id和score
    db.update_key(test_uid, {"province_id": "1", "score": "666", "school": "北京大学", "major": "计算机科学与技术"})
    print(db.get_key(test_uid))
    # 重置键值对
    db.reset_value(test_uid)
    print(db.get_key(test_uid))