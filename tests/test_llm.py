import requests
import redis
import sys
import os

# 获取当前文件的绝对路径，然后找到它的父级目录（即项目根目录）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from src.gaokaollm.agent.rag.mixrag.database_redis import RedisDatabase

# 构造测试用的键值对，键设为 "test"，值各字段初始化为空
redis_db = RedisDatabase()
test_uid = "test"
test_value = {
    "province_id": "3",
    "elective_subjects": "['物理', '生物', '政治']",
    "score": "555"
}

# 如果键不存在则创建，否则更新为空
if not redis_db.get_key(test_uid):
    redis_db.create_key(test_uid, test_value)
else:
    redis_db.update_key(test_uid, test_value)
print(f"已设置测试Redis键 '{test_uid}' ，内容：{redis_db.get_key(test_uid)}")

# 非流式测试
url = 'http://127.0.0.1:5002/llm/askAgent'

# 定义请求数据
# requests_data = [
#     {'content': '请给出志愿填报建议', 'history': [], "uid": "test", "score": "", "elective_subjects": "", "province_id": ""},
#     {'content': '我考了595分', 'history': ['请给出志愿填报建议', '您的输入缺少以下信息：分数信息、省份信息和选考信息。请提供完整的分数、您所在的省份以及选考科目，以便我们继续处理。'], "uid": "test", "score": "", "elective_subjects": "", "province_id": ""},
#     {'content': '我来自浙江省', 'history': ['请给出志愿填报建议', '您的输入缺少以下信息：分数信息、省份信息和选考信息。请提供完整的分数、您所在的省份以及选考科目，以便我们继续处理。', '我考了595分', '您的输入缺少以下信息：省份信息和选考信息。请提供您所在的省份以及选考科目，以便我们继续处理。'], "uid": "test", "score": "", "elective_subjects": "", "province_id": ""},
#     {'content': '我选了理化生', 'history': ['请给出志愿填报建议', '您的输入缺少以下信息：分数信息、省份信息和选考信息。请提供完整的分数、您所在的省份以及选考科目，以便我们继续处理。', '我考了595分', '您的输入缺少以下信息：省份信息和选考信息。请提供您所在的省份以及选考科目，以便我们继续处理。', '我来自浙江省', '您的输入缺少选考信息。请提供您的选考科目，以便我们继续处理。'], "uid": "test", "score": "", "elective_subjects": "", "province_id": ""}
# ]
requests_data = [
    {'content':"请帮我填报志愿", "history":["你好!有什么关于高校报名方面的问题需要咨询吗?你可以告诉我具体的需求，比如你想了解哪个学校的哪些专业、报名流程等信息。"], "uid":"test", "score":"555", "elective_subjects":"'物理', '生物', '政治'", "province_id":"3"},
]

# 依次发起请求
for data in requests_data:
    response = requests.post(url, json=data)
    print(response.text)

# # 流式测试
# url = 'http://127.0.0.1:5003/llm/askLlamaStream'
# data = {'content': '清华大学在哪里？'}
# response = requests.post(url, json=data, stream=True)
# for chunk in response.iter_content(chunk_size=None):
#     if chunk:
#         print(chunk.decode('utf-8'), end='',flush=True)
