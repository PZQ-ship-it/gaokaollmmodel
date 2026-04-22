import redis
import logging
import json
import multiprocessing
import time
from functools import partial
import traceback
import os
import sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from src.gaokaollm.agent.config.settings import REDIS_HOST, REDIS_PORT, REDIS_PASSWORD
from src.gaokaollm.model.embedding_model import CustomEmbeddings

# 配置日志记录
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

embedding_executor = ThreadPoolExecutor(max_workers=2)


def _get_embeddings_v2_key(user_key: str) -> str:
    return f"{user_key}:emb:v2"


def _encode_vector_to_f32_bytes(vector) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes(order="C")


def _decode_vector_from_f32_bytes(vector_bytes: bytes):
    if not vector_bytes:
        return []
    return np.frombuffer(vector_bytes, dtype=np.float32).tolist()

def worker_calculate_embeddings(uid, tasks):
    """后台工作进程，计算嵌入向量并存入用户Redis键"""
    try:  
        # Redis连接设置
        r_text = redis.StrictRedis(
            host=REDIS_HOST, port=REDIS_PORT, password=REDIS_PASSWORD, 
            decode_responses=True  # 文本模式
        )
        r_bin = redis.StrictRedis(
            host=REDIS_HOST, port=REDIS_PORT, password=REDIS_PASSWORD,
            decode_responses=False  # 二进制模式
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
            
            # 获取用户Redis键
            user_key = f"llm:generate:user:msg:{uid}"
            embeddings_v2_key = _get_embeddings_v2_key(user_key)
            
            # 使用共享的CustomEmbeddings实例
            embeddings = CustomEmbeddings()
            
            # 准备所有向量的容器
            all_embeddings = []
            
            # 处理每个任务
            success_count = 0
            for i, (field, text, weight) in enumerate(tasks):
                try:
                    print(f"[Worker] {uid} 计算向量 {i+1}/{len(tasks)}: {field} = '{text}'")
                    
                    # 执行向量计算
                    vector = embeddings.embed_query(text)
                    
                    # 确保向量是普通列表
                    if hasattr(vector, 'tolist'):
                        vector_list = vector.tolist()
                    else:
                        vector_list = list(vector)
                    
                    print(f"[Worker] {uid} 计算完成: {field}, 向量维度={len(vector_list)}")
                    
                    # 添加到容器
                    all_embeddings.append({
                        "field": field,
                        "text": text,
                        "weight": weight,
                        "vector": [float(x) for x in vector_list]  # 确保是JSON兼容的浮点数
                    })
                    
                    success_count += 1
                    
                except Exception as e:
                    print(f"[Worker] {uid} 处理任务 {i+1}/{len(tasks)} 出错: {e}")
                    traceback.print_exc()
            
            # 将所有嵌入向量作为JSON字符串存储到用户键中的'embeddings'字段
            if all_embeddings:
                embeddings_json = json.dumps(all_embeddings)

                # 新结构（v2）：二进制向量 + 分字段存储，使用 pipeline 批量写
                v2_mapping = {
                    b"format": b"f32le-v1",
                    b"count": str(len(all_embeddings)).encode("utf-8")
                }
                for idx, item in enumerate(all_embeddings):
                    idx_bytes = str(idx).encode("utf-8")
                    text_value = str(item.get("text", "")).encode("utf-8")
                    weight_value = str(item.get("weight", 0)).encode("utf-8")
                    vector_bytes = _encode_vector_to_f32_bytes(item.get("vector", []))

                    v2_mapping[b"t:" + idx_bytes] = text_value
                    v2_mapping[b"w:" + idx_bytes] = weight_value
                    v2_mapping[b"v:" + idx_bytes] = vector_bytes

                pipe_bin = r_bin.pipeline(transaction=False)
                pipe_bin.delete(embeddings_v2_key)
                pipe_bin.hset(embeddings_v2_key, mapping=v2_mapping)
                pipe_bin.execute()

                # 旧结构（legacy）：继续保留，确保兼容（双写）
                pipe_text = r_text.pipeline(transaction=False)
                pipe_text.hset(user_key, "embeddings", embeddings_json)
                
                # 更新状态
                pipe_text.hset(f"{uid}_embedding_status", mapping={
                    "status": "completed",
                    "message": f"Completed {success_count}/{len(tasks)} tasks",
                    "count": str(success_count)
                })
                pipe_text.execute()
                print(f"[Worker] {uid} 完成所有任务: {success_count}/{len(tasks)} 个向量成功")
            else:
                r_bin.delete(embeddings_v2_key)
                r_text.hset(f"{uid}_embedding_status", "status", "failed")
                r_text.hset(f"{uid}_embedding_status", "message", "No vectors stored")
                print(f"[Worker] {uid} 任务失败: 未存储任何向量")
            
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
    
    # 修改get_embeddings方法以使用管道批量获取
    
    def get_embeddings(self):
        """从用户键获取计算好的向量嵌入"""
        # 检查状态并等待完成
        max_wait = 10  # 等待10秒
        wait_time = 0
        interval = 0.1 # 每次等待时间
        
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
            
            # 每秒打印一次等待信息
            if wait_time == 0 or wait_time % 1 < interval:
                print(f"[GetEmbed] 用户 {self.uid} 正在等待向量计算完成... ({wait_time:.1f}/{max_wait}秒, 状态: {status})")
            
            time.sleep(interval)
            wait_time += interval
        
        # 获取用户键中的embeddings字段
        embeddings_data = []
        try:
            # 获取用户键
            key = self.redis_db.generate_key(self.uid)
            embeddings_v2_key = _get_embeddings_v2_key(key)

            # 优先读取新结构（v2）
            v2_payload = self.r.hgetall(embeddings_v2_key)
            if v2_payload:
                try:
                    count_raw = v2_payload.get(b"count", b"0")
                    count = int(count_raw.decode("utf-8"))
                    for idx in range(count):
                        idx_b = str(idx).encode("utf-8")
                        text_raw = v2_payload.get(b"t:" + idx_b)
                        weight_raw = v2_payload.get(b"w:" + idx_b)
                        vector_raw = v2_payload.get(b"v:" + idx_b)

                        if text_raw is None or weight_raw is None or vector_raw is None:
                            continue

                        text = text_raw.decode("utf-8")
                        weight = float(weight_raw.decode("utf-8"))
                        vector = _decode_vector_from_f32_bytes(vector_raw)
                        embeddings_data.append((text, weight, vector))

                    if embeddings_data:
                        print(f"[GetEmbed] 用户 {self.uid} 成功从v2获取 {len(embeddings_data)} 个向量")
                        return embeddings_data
                except Exception as v2_err:
                    print(f"[GetEmbed] 用户 {self.uid} v2解码失败，回退legacy: {v2_err}")
            
            # 回退读取旧结构（legacy JSON）
            embeddings_json = self.r_text.hget(key, "embeddings")
            
            if not embeddings_json:
                print(f"[GetEmbed] 用户 {self.uid} 未找到嵌入向量数据")
                return []
            
            # 解析JSON数据
            all_embeddings = json.loads(embeddings_json)
            
            for emb in all_embeddings:
                try:
                    embeddings_data.append((emb["text"], emb["weight"], emb["vector"]))
                except Exception as e:
                    print(f"[GetEmbed] 用户 {self.uid} 解析嵌入向量时出错: {e}")
            
            print(f"[GetEmbed] 用户 {self.uid} 成功获取 {len(embeddings_data)} 个向量")
            
        except Exception as e:
            print(f"[GetEmbed] 用户 {self.uid} 获取向量数据失败: {e}")
            import traceback
            traceback.print_exc()
        
        return embeddings_data
    
    def clear_embeddings(self):
        """清除存储的嵌入向量"""
        # 清除用户键中的embeddings字段
        key = self.redis_db.generate_key(self.uid)
        self.r_text.hdel(key, "embeddings")
        self.r.delete(_get_embeddings_v2_key(key))
        
        # 清除状态键
        self.r_text.delete(f"{self.uid}_embedding_status")
    
        # 在search_with_filters_vectorized和search_without_segmentation_vectorized中添加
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
    
    # 在函数中使用
