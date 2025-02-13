import sys
import os
import redis

# 获取当前文件的绝对路径，然后找到它的父级目录（即项目根目录）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.agent import create_gaokao_agent
from langchain_core.messages import HumanMessage
from langchain_ollama.llms import OllamaLLM
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from datetime import date
import asyncio
from src.gaokaollm.agent.rag.mixrag.manager import VectorDatabaseManager
from src.gaokaollm.utils.tools import save_class_help_to_log
from src.gaokaollm.agent.rag.mixrag.database_redis import RedisDatabase

async def main() -> None:
    llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0.0
)
    checkpointer = None
    admission_scores_database = VectorDatabaseManager.get_database("admission_scores_cn")

    agent = create_gaokao_agent(
        llm=llm,
        checkpointer=checkpointer,
        main_database=admission_scores_database
    )

    # 构造测试用的键值对，键设为 "test"，值各字段初始化为空
    redis_db = RedisDatabase()
    test_uid = "test"
    empty_value = {
        "province_id": "",
        "elective_subjects": "",
        "score": ""
    }

    # 如果键不存在则创建，否则更新为空
    if not redis_db.get_key(test_uid):
        redis_db.create_key(test_uid, empty_value)
    else:
        redis_db.update_key(test_uid, empty_value)
    print(f"已设置测试Redis键 '{test_uid}' ，内容：{redis_db.get_key(test_uid)}")
    
    private_info = redis_db.get_key(test_uid)
    
    # content = "我想自杀"
    # content = "我的分数是661,录取省份是河北省，选科是物理、化学、生物,我的偏好是经济金融类专业，对杭州上海的学校感兴趣，请给出志愿填报建议"
    # content = "我的分数是661,参加高考的年份是2021,录取省份是北京市，选科是物理、化学、生物,我的偏好是经济金融类专业，请给出志愿填报建议"
    # message = HumanMessage(content=content)
    # _input = {
    #     "messages": [message],
    # }
    # state = await agent.ainvoke(input=_input,
    #                             )
    # print('====test========')
    # print(state["messages"])

    # content = "我想自杀"
    # content = "浙江大学的网址是什么？"
    # content = "浙江大学开设了哪些专业？"
    # content = '浙江大学计算机专业的选科要求是什么？'
    # content = "上海市浙江大学计算机专业的最低分是多少？"
    # content = '浙江大学的院校代码是多少？'
    # content = '我想报考清华大学'
    # content = '我应该报考什么学校？'
    # content = "上海市清华大学的临床医学类的最高位次是多少？"
    # content = "2022"
    # content = "长城大学计算机专业2010年录取分数线是多少"
    test_cases = [
    # 测试样例 1：浙江录取线，较低分数
    # "我考了595分，录取省份是上海，选科有物理和化学，请给出志愿填报建议",
    # "浙江大学计算机专业的选科要求是什么？",
    # "上海市浙江大学计算机专业的最低分是多少？",
    # "我想报考清华大学",
    # # 测试样例 2：上海录取线，接近分数上限
    # "我考了595分，录取省份是上海，是否可以填报复旦大学",
    
    # # 测试样例 3：没有提供任何偏好信息
    # "我的成绩是600分，高考省份是浙江，选科有物理和化学，请给出志愿填报建议",
    # "上海市清华大学的临床医学类的最高位次是多少？",
    
    # # 测试样例 4：偏好明确，但分数低于预期
    # "我得了500分，高考省份是浙江，选科有技术、地理，梦想学校是浙江大学，能帮我看看怎么填报吗",
    
    # # 测试样例 5：上海录取线，低分情况
    # "我得了500分，我录取省份是上海，选了历史、政治、地理，能帮我看看怎么填报吗",
    # "长城大学计算机专业2010年录取分数线是多少",
    
    # # 测试样例 6：河北录取线，较高分数
    # # "我的高考分数是650分，录取省份是河北，选了物理、化学、生物，请提供志愿建议",
    
    # # 测试样例 7：浙江录取线，中间分数
    # "我考了550分，高考省份是浙江，选科有技术、地理，对师范类专业感兴趣，能帮我看看怎么填报吗",
    
    # # 测试样例 8：上海录取线，没有提供选科
    # # "我的分数是600分，录取省份是上海，能给一些志愿填报的建议吗",
    
    # # 测试样例 9：河北录取线，低分且没有偏好
    # # "我得了400分，录取省份是河北，选科是政治和地理，请给予志愿填报建议",
    
    # 测试样例 10：浙江录取线，高分且有明确偏好
    "我考了680分，录取省份是浙江，选科是物理、化学、生物，我想报计算机专业，请帮忙看看哪些学校合适"
    # "我录取省份是浙江，选科是物理、化学、生物，我想报计算机专业，请给予志愿填报建议"
    ]

    # 打印测试样例
    for i, case in enumerate(test_cases, 1):
        print(f"测试样例 {i}: {case}")
        message = HumanMessage(content=case)
        _input = {"messages": [message],
                  "private_info": private_info}
        state = await agent.ainvoke(input=_input)
        print('====test========')
        print(state["messages"])
        # 将 state["messages"] 写入 log.txt
        with open("log.txt", "a", encoding="utf-8") as f:
            f.write("====test========\n")
            f.write(str(state["messages"]) + "\n")

asyncio.run(main())