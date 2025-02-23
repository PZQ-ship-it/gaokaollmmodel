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
    {'uid':'a','history':[{'告诉我清华大学录取分数': '0'}, {'您好！根据我查询到的信息，清华大学不同年份、不同省份和不同专业的录取分数线有所不同。以下是部分数据：\n\n- 2023年，计算机类（江苏）：最低分694，最低位次1。\n- 2020年，计算机类（北京）：最低分687，最低位次369。\n- 2023年，自动化类（天津）：最低分703，最低位次1。\n- 2022年，计算机类（江苏）：最低分678，最低位次1；计算机类（天津）：最低分713，最低位次29。\n\n这些数据仅供参考。具体录取分数线可能会因当年报考人数、招生计划等因素有所变化。如果您需要更详细或最新的信息，建议直接咨询清华大学招生办公室或关注其官方发布的信息。': '1'}, {'在浙江的录取分数':'0'},{"""您好！根据我查询到的信息，清华大学在浙江省不同年份和不同专业的录取分数线有所不同。以下是部分数据：

- 2024年，临床医学类：最低分708，最低位次59。
- 2023年，临床医学类：最低分704，最低位次69；文科试验班类（通用基础类）：最低分716，最低位次2。
- 2022年，临床医学类：最低分696，最低位次67；文科试验班类（通用基础类）：最低分710，最低位次1。
- 2020年，临床医学类：最低分704，最低位次30；文科试验班类（通用基础类）：最低分721，最低位次1。

这些数据仅供参考。具体录取分数线可能会因当年报考人数、招生计划等因素有所变化。如果您需要更详细或最新的信息，建议直接咨询清华大学招生办公室或关注其官方发布的信息。""":'1'}], 'content': '浙江大学计算机的选科要求是什么？'}
]

# requests_data = [
#     {'uid':'a','history':[], 'content': '在浙江的录取分数'}
# ]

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
