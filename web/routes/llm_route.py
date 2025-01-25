from flask import Blueprint, request, Response, jsonify

from departed.chains import chain
from departed.prompt_template import prompt
from departed.llm_api import llm_api
# from src.gaokaollm.utils.Logger import Logger
from src.gaokaollm.utils.tools import preprocess_func_jieba_keyword_tfidf
from src.gaokaollm.agent.rag.mixrag.manager import VectorDatabaseManager
from src.gaokaollm.agent import create_gaokao_agent
from src.gaokaollm.agent.config.truncationConfig import TruncationConfig

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from datetime import date
import asyncio

from src.gaokaollm.utils.tools import concat_history_and_content

# logger = Logger()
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
@llm_route_bp.route('/askAgent', methods=['POST'])
async def ask_agent():
    llm_truncation_config = TruncationConfig(
       token_counter=len,
       max_tokens=100000,
       start_on="human",
    )
    llm = ChatOllama(model="qwen2.5:7b")
    agent = create_gaokao_agent(
        llm=llm,
        main_database=admission_scores_database,
        llm_truncation_config=llm_truncation_config)
    
    raw_data = request.json
    content = raw_data.get('content')       # 用户输入
    history = raw_data.get('history')       # 对话历史

    # 拼接历史和用户问题
    messages = concat_history_and_content(history, content)
    _input = {
        "messages": messages, 
    }
    # 调用异步函数
    state = await agent.ainvoke(input=_input)

    print('GGGGGGGGGGGGGGGGGG')
    print(state)

    return state["messages"][-1].content