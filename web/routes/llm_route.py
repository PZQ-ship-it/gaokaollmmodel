from flask import Blueprint, request, Response, jsonify
import redis
from departed.chains import chain
from departed.prompt_template import prompt
from departed.llm_api import llm_api
from src.gaokaollm.utils.Logger import Logger
from src.gaokaollm.utils.tools import preprocess_func_jieba_keyword_tfidf
from src.gaokaollm.agent.rag.mixrag.manager import VectorDatabaseManager
from src.gaokaollm.agent import create_gaokao_agent
from src.gaokaollm.agent.config.truncationConfig import TruncationConfig
from src.gaokaollm.agent.rag.mixrag.database_redis import RedisDatabase
from langchain_core.messages import HumanMessage, AIMessageChunk
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from src.gaokaollm.agent.config.settings import OPENAI_API_BASE, OPENAI_API_KEY, MODEL_NAME
from langgraph.checkpoint.memory import MemorySaver
from datetime import date
import asyncio

from src.gaokaollm.utils.tools import concat_history_and_content

logger = Logger()
llm_route_bp = Blueprint('llm_route', __name__)
admission_scores_database = VectorDatabaseManager.get_database("admission_scores_cn")

# 非流式
@llm_route_bp.route('/askLlama', methods=['POST'])
def ask_llama():
    raw_data = request.json
    user_input = raw_data.get('content')  # 获取用户输入

    retriever_results = []
    retriever_flags = []  # 去重的标识
    rag_result = ''
    # 提取问题中的关键词，并且对每个关键词进行检索
    for key_word in preprocess_func_jieba_keyword_tfidf(user_input):
        retriever_result, metadata = admission_scores_database.search(key_word)
        for i in range(len(retriever_result)):
            if metadata[i] not in retriever_flags:
                # print(retriever_result[i])
                # print(metadata[i])
                # retriever_results.append(retriever_result[i])
                retriever_flags.append(metadata[i].get("row"))
                rag_result += retriever_result[i] + '\n'

    # llama的context length位8k，进行截断
    rag_result = rag_result[:6000]

    llm_output = chain.invoke({"rag_result": rag_result, "user_input":user_input})
    return llm_output

    ## 调用api进行输出
    # llm_input = prompt.format(rag_result, user_input)
    # return Response(llm_api(llm_input), content_type='text/plain')

# 流式地生成答案
def generate_stream_answers(rag_result, user_input):
    for chunk in chain.stream({"rag_result": rag_result, "user_input": user_input}):
        yield chunk

# 流式
@llm_route_bp.route('/askLlamaStream', methods=['POST'])
def ask_llama_stream():
    raw_data = request.json
    user_input = raw_data.get('content')  # 获取用户输入

    retriever_results = []
    retriever_flags = []  # 去重的标识
    rag_result = ''
    # 提取问题中的关键词，并且对每个关键词进行检索
    for key_word in preprocess_func_jieba_keyword_tfidf(user_input):
        retriever_result, metadata = admission_scores_database.search(key_word)
        for i in range(len(retriever_result)):
            if metadata[i] not in retriever_flags:
                retriever_flags.append(metadata[i].get("row"))
                rag_result += retriever_result[i] + '\n'

    # llama的context length位8k，进行截断
    rag_result = rag_result[:6000]

    return Response(generate_stream_answers(rag_result, user_input), content_type='text/plain')

######### Agent api  ##########
# 非流式 agent
######### Agent api  ##########
# 非流式 agent
@llm_route_bp.route('/askAgent', methods=['POST'])
async def ask_agent():
    raw_data = request.json
    logger.info(f"从工程后端获取的数据:{raw_data}")
    # 从工程后端获取的数据
    user_id = raw_data.get('uid')
    user_score = raw_data.get('score')
    elective_subjects = raw_data.get('elective_subjects')
    province_id = raw_data.get('province_id')
    content = raw_data.get('content')           # 用户输入
    history = raw_data.get('history')           # 对话历史
    agent_type = raw_data.get('agent_type')     
    print("user_id", user_id)
    print("content", content)
    print("history", history)

    if agent_type == 0:
        llm = ChatOllama(model="qwen2.5:7b",
                        temperature=0.0)
        core_llm = llm
    elif agent_type == 1:
        llm = ChatOpenAI(
            openai_api_base = OPENAI_API_BASE,
            openai_api_key = OPENAI_API_KEY,
            model_name = MODEL_NAME,
            temperature=0.01,
            verbose=True,
        )
        core_llm = llm
    elif agent_type == 2:
        llm = ChatOllama(model="qwen2.5:7b",
                         temperature=0.0)
        core_llm = ChatOllama(model="deepseek-r1:14b",
                              temperature=0.0)
    else:
        llm = ChatOllama(model="qwen2.5:7b",
                        temperature=0.0)
        core_llm = llm
    
    llm_truncation_config = TruncationConfig(
       token_counter=len,
       max_tokens=10000,
       start_on="human",
    )
    agent = create_gaokao_agent(
        llm=llm,
        core_llm=core_llm,
        main_database=admission_scores_database,
        llm_truncation_config=llm_truncation_config)

    # 构造 Redis 键值对数据（缺失的字段默认填充为空）
    def sanitize_value(value):
        return "" if value in [None, "None", '', ""] else str(value)
    
    def sanitize_time(value):
        return "" if value is None else str(value)
    
    redis_data = {
        "province_id": sanitize_value(province_id),
        "elective_subjects": sanitize_value(elective_subjects),  # 允许前端传入 list 或字符串
        "score": sanitize_value(user_score)
    }
    # 提取 update_time 字段（注意，该字段传入为 long 类型，转换为字符串后存储与对比）
    update_time_in = sanitize_time(raw_data.get('user_info_update_at'))
    redis_data["update_time"] = update_time_in
    print("redis_data", redis_data)
    
    # 使用封装好的 RedisDatabase 进行操作
    redis_db = RedisDatabase()
    current_data = redis_db.get_key(user_id)
    print("get_key", current_data)
    
    # 仅当传来的 update_time 字段不为空且与 redis 中对应字段不同，或者 redis 中没有数据时，才更新
    need_update = False
    if not current_data:
        need_update = True
    elif update_time_in and (("update_time" not in current_data) or (current_data.get("update_time") != update_time_in)):
        need_update = True
    
    if need_update:
        redis_db.update_key(user_id, redis_data)
        print("Updated Redis data.")
    else:
        print("No update required for Redis data.")
    print("get_key after update", redis_db.get_key(user_id))

    # 获取私有信息（后续 agent 内部使用，不加入上下文）
    private_info = user_id
    print("private_info", private_info)

    # 拼接历史和用户问题
    messages = concat_history_and_content(history, content)
    print("messages after concat:", messages)
    _input = {
        "messages": messages,
        "private_info": private_info  # 私有信息，仅供内部处理
    }
    # 调用异步函数
    state = await agent.ainvoke(input=_input)

    return state["messages"][-1].content

# 流式 agent
@llm_route_bp.route('/askAgentStream', methods=['POST'])
async def ask_agent_stream():
    """流式返回agent回答的路由，支持状态更新和token级输出"""
    raw_data = request.json
    logger.info(f"从工程后端获取的数据:{raw_data}")
    # 从工程后端获取的数据
    user_id = raw_data.get('uid')
    user_score = raw_data.get('score')
    elective_subjects = raw_data.get('elective_subjects')
    province_id = raw_data.get('province_id')
    content = raw_data.get('content')           # 用户输入
    history = raw_data.get('history')           # 对话历史
    agent_type = raw_data.get('agent_type')  
    
    # 配置模型
    if agent_type == 0:
        llm = ChatOllama(model="qwen2.5:7b", temperature=0.0)
        core_llm = llm
    elif agent_type == 1:
        llm = ChatOpenAI(
            openai_api_base = OPENAI_API_BASE,
            openai_api_key = OPENAI_API_KEY,
            model_name = MODEL_NAME,
            temperature=0.01,
            verbose=True,
        )
        core_llm = llm
    elif agent_type == 2:
        llm = ChatOllama(model="qwen2.5:7b", temperature=0.0)
        core_llm = ChatOllama(model="deepseek-r1:14b", temperature=0.0)
    else:
        llm = ChatOllama(model="qwen2.5:7b", temperature=0.0)
        core_llm = llm
    
    # 配置agent
    llm_truncation_config = TruncationConfig(
       token_counter=len,
       max_tokens=10000,
       start_on="human",
    )
    agent = create_gaokao_agent(
        llm=llm,
        core_llm=core_llm,
        main_database=admission_scores_database,
        llm_truncation_config=llm_truncation_config)

    # Redis处理逻辑保持不变...
    # 处理Redis相关操作（与原代码相同）
    def sanitize_value(value):
        return "" if value in [None, "None", '', ""] else str(value)
    
    def sanitize_time(value):
        return "" if value is None else str(value)
    
    redis_data = {
        "province_id": sanitize_value(province_id),
        "elective_subjects": sanitize_value(elective_subjects), 
        "score": sanitize_value(user_score)
    }
    update_time_in = sanitize_time(raw_data.get('user_info_update_at'))
    redis_data["update_time"] = update_time_in
    
    redis_db = RedisDatabase()
    current_data = redis_db.get_key(user_id)
    
    need_update = False
    if not current_data:
        need_update = True
    elif update_time_in and (("update_time" not in current_data) or (current_data.get("update_time") != update_time_in)):
        need_update = True
    
    if need_update:
        redis_db.update_key(user_id, redis_data)

    # 拼接历史和用户问题
    messages = concat_history_and_content(history, content)
    _input = {
        "messages": messages,
        "private_info": user_id  # 私有信息，仅供内部处理
    }

    # 创建流式响应生成器，同时支持状态更新和token级流式输出
    async def generate():
        # 使用stream_mode="custom"获取状态更新
        async def stream_custom():
            async for chunk in agent.astream(input=_input, stream_mode="custom"):
                if isinstance(chunk, str) and chunk.startswith("正在"):
                    yield f"STATUS: {chunk}\n"
        
        # 使用stream_mode="messages"获取token级输出
        async def stream_messages():
            first = True
            gathered = None
            
            async for msg, metadata in agent.astream(input=_input, stream_mode="messages"):
                if msg.content:
                    yield f"TOKEN: {msg.content}\n"
                
                if isinstance(msg, AIMessageChunk):
                    if first:
                        gathered = msg
                        first = False
                    else:
                        gathered = gathered + msg
            
            # 发送完整的最终回答
            if gathered and gathered.content:
                yield f"FINAL: {gathered.content}\n"
        
        # 先执行状态更新流
        async for chunk in stream_custom():
            yield chunk
        
        # 再执行token级输出流
        async for chunk in stream_messages():
            yield chunk

    return Response(generate(), content_type='text/event-stream')