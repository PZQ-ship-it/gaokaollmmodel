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
# url = 'http://127.0.0.1:5002/llm/askAgent'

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
# for data in requests_data:
#     response = requests.post(url, json=data)
#     print(response.text)



# # 流式测试
# url = 'http://127.0.0.1:5003/llm/askLlamaStream'
# data = {'content': '清华大学在哪里？'}
# response = requests.post(url, json=data, stream=True)
# for chunk in response.iter_content(chunk_size=None):
#     if chunk:
#         print(chunk.decode('utf-8'), end='',flush=True)


# 在文件末尾添加以下代码

# 在流式Agent测试部分进行修改
print("\n开始测试流式Agent (askAgentStream)...")
url = 'http://127.0.0.1:5002/llm/askAgentStream'

# 使用已有的测试数据中的第一个请求
test_data = requests_data[0]

# 发起流式请求
print(f"发送请求: {test_data['content']}")
print("=" * 60)
print("实时流式输出:")
print("=" * 60)
response = requests.post(url, json=test_data, stream=True)

# 处理流式响应
chunk_count = 0
status_updates = []
tokens = []
final_response = None

# 用于实时显示的累积响应内容
accumulated_response = ""

for chunk in response.iter_content(chunk_size=None):
    if chunk:
        chunk_count += 1
        chunk_str = chunk.decode('utf-8')
        
        # 打印原始数据包序号和类型，不打断流式体验
        chunk_type = None
        
        # 根据不同前缀处理不同类型的响应
        if chunk_str.startswith("STATUS: "):
            status_update = chunk_str.replace("STATUS: ", "").strip()
            status_updates.append(status_update)
            print(f"\n>>> 状态更新 #{chunk_count}: {status_update}")
            chunk_type = "状态"
            
        elif chunk_str.startswith("TOKEN: "):
            token = chunk_str.replace("TOKEN: ", "").strip()
            tokens.append(token)
            # 直接打印token内容，无需添加前缀，模拟真实流式效果
            print(token, end="", flush=True)
            accumulated_response += token
            chunk_type = "文本"
            
        elif chunk_str.startswith("FINAL: "):
            final_response = chunk_str.replace("FINAL: ", "").strip()
            chunk_type = "完成"
            # 完成信息不直接打印，避免干扰最终效果
            
        else:
            print(f"\n>>> 未识别内容 #{chunk_count}: {chunk_str}")
            chunk_type = "未知"
            
        # 以不显眼的方式记录每个块的元信息（可选，便于调试）
        if chunk_count % 10 == 0:  # 每10个数据包才打印一次元信息，减少干扰
            print(f"\n[收到第{chunk_count}个数据包，类型:{chunk_type}]", end="", flush=True)

# 打印统计信息
print("\n\n" + "=" * 60)
print("流式Agent测试结果汇总:")
print(f"接收到的数据包总数: {chunk_count}")
print(f"状态更新数量: {len(status_updates)}")
print(f"收到token数量: {len(tokens)}")
print(f"最终回答是否收到: {'是' if final_response else '否'}")

# 检查流式积累的响应与最终响应是否一致
if final_response and accumulated_response:
    is_consistent = final_response == accumulated_response
    print(f"流式累积内容与最终响应一致: {'是' if is_consistent else '否'}")
    if not is_consistent:
        print(f"长度差异: 流式累积={len(accumulated_response)}字符, 最终响应={len(final_response)}字符")

# 确保保存完整回答到文件
with open("complete_stream_response.txt", "w", encoding="utf-8") as f:
    if final_response:
        f.write(final_response)
    else:
        f.write(accumulated_response if accumulated_response else "未收到完整回答")

print(f"\n完整响应已保存到 complete_stream_response.txt")