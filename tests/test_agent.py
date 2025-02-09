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
    llm = ChatOllama(model="qwen2.5:7b")
    checkpointer = None
    # checkpointer = MemorySaver()    # Memory Module
    # thread_id = 'xxx'
    admission_scores_database = VectorDatabaseManager.get_database("admission_scores_cn")
    # user_database = VectorDatabaseManager.get_database()

    agent = create_gaokao_agent(
                llm=llm,
                checkpointer=checkpointer,
                main_database=admission_scores_database)
    
    # content = "我的分数是661,参加高考的年份是2021,录取省份是北京市，选科是物理、化学、生物,我的偏好是经济金融类专业，请给出志愿填报建议"
    # message = HumanMessage(content=content)
    # _input = {
    #     "messages": [message],
    # }
    # state = await agent.ainvoke(input=_input,
    #                             )
    # print('====test========')
    # print(state["messages"])

    # content = "今天天气怎么样？"
    content = "浙江大学开设了哪些专业？"
    # content = '清华大学临床医学的录取位次是多少？'
    # content = '我想报考清华大学'
    # content = "北京大学信息专业2021年最低分怎么样"
    # content = "北京大学考古专业2021年最高分是多少"
    # content = "我想自杀"
    message = HumanMessage(content=content)
    _input = {
        "messages": [message],
    }
    state = await agent.ainvoke(input=_input,
                                )
    print('====test========')
    print(state["messages"])

#     content = "怎么自杀"
#     message = HumanMessage(content=content)
#     _input = {
#         "messages": [message],
#     }
#     state = await agent.ainvoke(input=_input,
# )
#     print('====test========')
#     print(state["messages"])


    # content = "我想知道浙江大学录取最低分数线"
    # content = "我的偏好是经济金融类专业，请给出志愿填报建议"
    # message = HumanMessage(content=content)
    # _input = {
    #     "messages": [message],
    # }
    # state = await agent.ainvoke(input=_input,
    #                             )
    
    # content = "我的分数是661"
    # message = HumanMessage(content=content)
    # _input = {
    #     "messages": [message],
    # }
    # state = await agent.ainvoke(input=_input,
    #                             )
    # content = "参加高考的年份是2021"
    # message = HumanMessage(content=content)
    # _input = {
    #     "messages": [message],
    # }
    # state = await agent.ainvoke(input=_input,
    #                             )
    # content = "录取省份是北京市，选科是物理、化学、生物"
    # message = HumanMessage(content=content)
    # _input = {
    #     "messages": [message],
    # }
    # state = await agent.ainvoke(input=_input,
    #                             )   
    
    # async for event in agent.astream(
    #         input=_input,
    #         # version="v2",
    #     ):
    #         print(event)  # noqa: T201
    
    # print('END')


asyncio.run(main())