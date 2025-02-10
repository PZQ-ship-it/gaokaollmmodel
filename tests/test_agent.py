import sys
import os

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
    content = '浙江大学计算机专业的选科要求是什么？'
    # content = "上海市浙江大学计算机专业的最低分是多少？"
    # content = '浙江大学的院校代码是多少？'
    # content = '我想报考清华大学'
    # content = '我应该报考什么学校？'
    # content = "上海市清华大学的临床医学类的最高位次是多少？"
    # content = "2022"
    # content = "长城大学计算机专业2010年录取分数线是多少"
    message = HumanMessage(content=content)
    _input = {"messages": [message]}
    state = await agent.ainvoke(input=_input)

    print('====test========')
    print(state["messages"])

    # 将 state["messages"] 写入 log.txt
    with open("log.txt", "a", encoding="utf-8") as f:
        f.write("====test========\n")
        f.write(str(state["messages"]) + "\n")

asyncio.run(main())