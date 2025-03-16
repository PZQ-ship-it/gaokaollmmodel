import redis
from src.gaokaollm.agent.config.settings import REDIS_HOST, REDIS_PORT, REDIS_PASSWORD
import logging

# 配置日志记录
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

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