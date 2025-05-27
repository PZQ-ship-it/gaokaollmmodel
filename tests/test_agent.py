import sys
import os
import redis
import multiprocessing

# 在导入其他模块前设置进程启动方式
if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)

# 获取当前文件的绝对路径，然后找到它的父级目录（即项目根目录）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.agent import create_gaokao_agent
from langchain_core.messages import HumanMessage, AIMessageChunk
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from datetime import date
import asyncio
from src.gaokaollm.agent.rag.mixrag.manager import VectorDatabaseManager
from src.gaokaollm.utils.tools import save_class_help_to_log
# from src.gaokaollm.agent.rag.mixrag.database_redis import RedisDatabase
from src.gaokaollm.utils.env_utils import activate_test_environment
from src.gaokaollm.agent.rag.factory_registry import FactoryRegistry

# ADD
from langfuse.callback import CallbackHandler
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-60d8b07b-cd85-4538-b0f9-5bd0c94a2510"
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-58237031-59cc-4ad2-b103-20b4795e3edf"
os.environ["LANGFUSE_HOST"] = "https://cloud.langfuse.com"
langfuse_handler = CallbackHandler()

activate_test_environment()

async def main() -> None:

    llm = ChatOllama(
        model="qwen3:4b",
        # model = "qwen2.5:7b",
        temperature=0.0
        # stream=True
    )
    core_llm = ChatOllama(
        model='qwen3:8b',
        #model = "qwen2.5:7b",
        temperature=0.0
    )
    # llm = ChatOpenAI(
    #     openai_api_base='https://dashscope.aliyuncs.com/compatible-mode/v1',
    #     openai_api_key='sk-c34e453855ab40119d73c61839451f15',
    #     model_name='qwen-turbo',
    #     temperature=0.01,
    #     verbose=True,
    # )

    #core_llm = llm

    checkpointer = None
    admission_scores_database = VectorDatabaseManager.get_database("admission_scores_cn")

    agent = create_gaokao_agent(
        llm=llm,
        core_llm=core_llm,
        checkpointer=checkpointer,
        main_database=admission_scores_database
    )

    # 构造测试用的键值对，键设为 "test"，值各字段初始化为空
    redis_db = FactoryRegistry.get_redis_database()
    test_uid = "test"
    empty_value = {
        "province_id": "3",
        "elective_subjects": "物理, 生物, 政治",
        "score": "666"
    }

    # 如果键不存在则创建，否则更新为空
    if not redis_db.get_key(test_uid):
        redis_db.create_key(test_uid, empty_value)
    else:
        # redis_db.update_key(test_uid, empty_value)
        pass
    # print(f"已设置测试Redis键 '{test_uid}' ，内容：{redis_db.get_key(test_uid)}")
    
    private_info = test_uid
    
   
    test_cases = [
    
    # "我考了595分，录取省份是上海，选科有物理和化学，请给出志愿填报建议",
    # "浙江大学计算机专业的选科要求是什么？",
    # "上海市浙江大学计算机专业的最低分是多少？",
    # "我想报考清华大学",
    
    # "我考了595分，录取省份是上海，是否可以填报复旦大学",
    # "请给出志愿填报建议",
    # "我考了595分",
    # "录取省份是上海",
    # "选科有物理和化学",
   
    # "我的成绩是600分，高考省份是浙江，选科有物理和化学，请给出志愿填报建议",
    # "上海市清华大学的临床医学类的最高位次是多少？",
    
    
    # "我得了500分，高考省份是浙江，选科有技术、地理，梦想学校是浙江大学，能帮我看看怎么填报吗",
    
    
    # "我得了500分，我录取省份是上海，选了历史、政治、地理，能帮我看看怎么填报吗",
    # "长城大学计算机专业2010年录取分数线是多少",
    
   
    # "我的高考分数是650分，录取省份是河北，选了物理、化学、生物，请提供志愿建议",
    
   
    # "我考了550分，高考省份是浙江，选科有技术、地理，对师范类专业感兴趣，能帮我看看怎么填报吗",
    
   
    # "我的分数是600分，录取省份是上海，能给一些志愿填报的建议吗",
    
  
    # "我得了400分，录取省份是河北，选科是政治和地理，请给予志愿填报建议",
    # "我考了595分，我来自浙江省，我选了理化生，请给予志愿填报建议",
    # "我想报考清华大学，666分够么",
    # "请为我推荐高考志愿",
    # "我考了558分，录取省份是江苏，能报考浙江大学的计算机专业吗?",
    # "请问985高校的最低录取分数是多少?",
    # "我选了物理、化学，能报考哪些理工类专业?",
    
    # "我想报计算机专业，请给予志愿填报建议",
    # "我考了180分，来自浙江省，选科理化生，想报计算机专业",
    # "北京大学的最低分和平均分分别是多少？",
    # "北京大学的最低分是多少？",
    # "北京大学的平均分是多少？",
    "我选了物理、化学、生物，我能报考计算机专业吗?我偏好杭州和上海的学校",
    # "我考了600分，录取省份是浙江，选科是历史、地理、政治，我想报计算机专业，偏好杭州和上海的学校，请给予志愿填报建议",
    # "我来自河北，考了500分，选了历史政治生物，想读金融专业，请为我推荐志愿",
    # "浙江大学",
    # "计算机专业",
    # "分数线",
    # "要多少分",
    # "大学",
    # "专业",
    # "选科要求是什么",
    # "我来自河北，考了800分，选了历史政治生物，想读金融专业，请为我推荐志愿"
    # "我来自河北，考了700分，选了历史科学生物，想读金融专业，请为我推荐志愿",
    # "我来自河北，考了700分，选了历史物理生物，想读金融专业，请为我推荐志愿",
    # "我来自河北，考了700分，选了历史技术生物，想读金融专业，请为我推荐志愿",
    # "我来自浙江，考了700分，选了历史技术地理，想读金融专业，请为我推荐志愿",
    # "我来自浙江，考了700分，选了历史地理，想读金融专业，请为我推荐志愿",
    # "我来自浙江，考了100分，选了历史地理，想读金融专业，请为我推荐志愿",
    # "我来自浙江，考了200分，选了历史地理，想读金融专业，请为我推荐志愿"
    # "我来自浙江，考了300分，选了历史地理，想读金融专业，请为我推荐志愿",
    # "我来自浙江，考了400分，选了历史地理，想读金融专业，请为我推荐志愿",
    # "我来自浙江，考了500分，选了历史地理，想读金融专业，请为我推荐志愿",
    # "浙江大学",
    # "计算机专业",
    # "我录取省份是浙江，选科是物理、化学、生物，我想报计算机专业，请给予志愿填报建议"
    "我考了600分，录取省份是浙江，选科是物理，化学，生物，我想报计算机专业，偏好杭州和上海的学校，请给予志愿填报建议",
    ]
    thread_id = "test"
    # 打印测试样例
    for i, case in enumerate(test_cases, 1):
        redis_db.reset_value(test_uid)
        print(f"已重置测试Redis键 '{test_uid}' ，内容：{redis_db.get_key(test_uid)}")
        print("private_info:",private_info)
        print(f"测试样例 {i}: {case}")
        message = HumanMessage(content=case)
        _input = {"messages": [message],
                  "private_info": private_info}
        #   # 非流式调用
        # state = await agent.ainvoke(input=_input, config={"configurable": {"thread_id": thread_id}})
        state = await agent.ainvoke(input=_input, config={"configurable": {"thread_id": thread_id}, 
                                                          "callbacks": [langfuse_handler]
                                                         })
        print(state["messages"][-1].content)
        
#   # 将 state["messages"] 写入 log.txt
#         with open("log.txt", "a", encoding="utf-8") as f:
#             f.write("====test========\n")
#             f.write(str(state["messages"]) + "\n")
        # 流式调用：完整状态流式输出
        # async for chunk in agent.astream(input=_input, config={"configurable": {"thread_id": thread_id}}, stream_mode="values"):
        #     chunk["messages"][-1].pretty_print()

        # 流式调用：状态更新流式输出
        # async for chunk in agent.astream(input=_input, config={"configurable": {"thread_id": thread_id}},  stream_mode="updates"):
        #     for node, values in chunk.items():
        #         print(f"Receiving update from node: '{node}'")
        #         print(values)
        #         print("\n\n")

        # 流式调用：自定义流式输出
        # async for chunk in agent.astream(input=_input,stream_mode="custom"):
        #     print(chunk, flush=True)
        #流式调用：流式传输 LLM 令牌
        # first = True
        # async for msg, metadata in agent.astream(input=_input, stream_mode="messages"):
        #     if msg.content:
        #         print(msg.content, end="|", flush=True)

        #     if isinstance(msg, AIMessageChunk):
        #         if first:
        #             gathered = msg
        #             first = False
        #         else:
        #             gathered = gathered + msg

        #         if msg.tool_call_chunks:
        #             print(gathered.tool_calls)

asyncio.run(main())

