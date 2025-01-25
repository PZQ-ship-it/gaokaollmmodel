
import requests

# 非流式测试
url = 'http://127.0.0.1:5002/llm/askAgent'
# data = {'content': '我叫什么名字？', 'history':['你好','你好,我是AI','我叫张三','你好,张三,你想要知道有关高考的哪些信息呢？']}

# data = {'content': '2021年清华大学录取分数线是多少？', 'history':['你好','你好,我是AI','我叫张三','你好,张三,你想要知道有关高考的哪些信息呢？']}
data = {'content': '浙江大学的录取分数线是多少？','history':['你好','你好,我是AI','我叫张三','你好,张三,你想要知道有关高考的哪些信息呢？']}

# data = {'content': '浙江理工大学的录取分数线是多少？', 'history':[]}

response = requests.post(url, json=data)
print(response.text)





# # 流式测试
# url = 'http://127.0.0.1:5003/llm/askLlamaStream'
# data = {'content': '清华大学在哪里？'}
# response = requests.post(url, json=data, stream=True)
# for chunk in response.iter_content(chunk_size=None):
#     if chunk:
#         print(chunk.decode('utf-8'), end='',flush=True)
