from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import date  # noqa: TCH003
from typing import TYPE_CHECKING, Callable, Literal
from uuid import uuid4
import re,json
import random
from langchain_core.messages import (
    BaseMessage,
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.base import BaseCheckpointSaver
from typing import Annotated

from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from collections.abc import Sequence
from pathlib import Path

from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.language_models import BaseLanguageModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from langchain_core.runnables import RunnableConfig
from langchain_text_splitters import TextSplitter
from langgraph.types import StreamWriter
from typing_extensions import Optional
import pandas as pd
from functools import wraps
import langchain
import ast

from src.gaokaollm.agent.config.truncationConfig import TruncationConfig
from src.gaokaollm.agent.config.settings import MYSQL_DB, MYSQL_HOST, MYSQL_PASSWORD, MYSQL_PORT, MYSQL_USER,POSTGRES_PASSWORD,POSTGRES_HOST,POSTGRES_DB,POSTGRES_USER,REDIS_HOST, REDIS_PORT, REDIS_PASSWORD
from src.gaokaollm.agent.chains.safety_chain import create_safety_classifier
from src.gaokaollm.agent.chains.intention_recognition_chain import create_intention_recognition_classifier,create_detailed_intention_recognition_classifier,create_gaokao_question_classification_classifier,create_detailed_intention_recognition_missing_score_classifier, create_detailed_intention_recognition_missing_province_classifier, create_detailed_intention_recognition_missing_electives_classifier,create_ask_for_info_classifier,create_close_question_classification_classifier,create_open_question_classification_classifier,create_score_question_classification_classifier,create_close_question_detail_classification_classifier 
from src.gaokaollm.agent.chains.instruction_chain import create_agent
from src.gaokaollm.agent.chains.sql_chain import create_sql_generator
from src.gaokaollm.agent.chains.filter_chain import create_filter_generator
from src.gaokaollm.agent.chains.rewrite_chain import create_rewrite_generator,create_aggregation_generator,create_intercept_generator,create_summary_generator
from src.gaokaollm.agent.prompt_generators import generate_safety_prompt,generate_get_message_prompt, generate_designed_agent_prompt, generate_not_support_prompt, generate_wrong_message_prompt, generate_high_or_low_score_agent_prompt, generate_low_score_prompt, generate_subject_requirement_prompt, generate_university_score_prompt,generate_combined_prompt
from src.gaokaollm.agent.rag.mixrag.vector_database_base import VectorDatabaseBase
# from src.gaokaollm.agent.rag.sqlrag.sqlManager import SqlManager
from src.gaokaollm.agent.rag.factory_registry import FactoryRegistry
# from src.gaokaollm.utils.Logger import get_logger
from src.gaokaollm.utils.tools import get_all_user_inputs,check_score_valid,check_elective_subjects_valid,get_province_name,check_score_low,province_score_line_dic,extract_all_fields_from_filter
from src.gaokaollm.agent.rag.mixrag.postgresManager import DatabaseManager
from src.gaokaollm.model.rerank_model import CustomReranker
from src.gaokaollm.agent.chains.university_score_chain import create_university_score_classifier
from src.gaokaollm.agent.chains.subject_requirement_chain import create_subject_requirement_classifier
# from src.gaokaollm.agent.rag.mixrag.database_redis import RedisAccessor
from src.gaokaollm.agent.rag.mixrag.entity import EntityManager  # 新增导入
from src.gaokaollm.utils.timer import time_this, time_block, global_timer

langchain.verbose = False
langchain.debug = False
langchain.llm_cache = False

class agentState(TypedDict):
    # Messages have the type "list". The `add_messages` function
    # in the annotation defines how this state key should be updated
    # (in this case, it appends messages to the list, rather than overwriting them)
    messages: Annotated[list, add_messages]     # message list
    user_input: str                             # user question
    private_info: str                           # private information

# 预加载学校、专业数据
entity_manager = EntityManager()
print(f"学校数量：{len(entity_manager.schools)}")
print(f"专业数量：{len(entity_manager.majors)}")

def create_gaokao_agent(
    llm: BaseLanguageModel,                             # 用于关键词提取的普通llm
    core_llm: BaseLanguageModel,                        # 用于执行关键生成的llm
    main_database: VectorDatabaseBase = None,           # faiss向量库，用于普通检索
    llm_truncation_config: TruncationConfig = None,     # 截断config
    checkpointer: BaseCheckpointSaver = None,           # 记忆模块，因为用了后端传过来的history，此处置None
    security: bool = True,                              # 是否进行安全检测
    intention_recognition: bool = True,                 # 是否进行意图识别
    sql_generation: bool = True,                        # 是否进行sql检索
    filter_generation: bool = True,                     # 是否提取分数、省份、选科
    university_score_classification: bool = True,       # 是否进行分数线查询
    subject_requirement: bool = True,                   # 是否进行选科要求检索
    rewrite: bool = True                                # 问题改写
) -> Runnable:
    
    if core_llm == None:
        core_llm = llm

    agent = create_agent(core_llm)

    # 修改所有LLM模型创建函数，应用装饰器
    # 替换safety_classifier的创建
    safety_classifier = None
    if security:
        @time_this("create_safety_classifier")
        def wrapped_create_safety_classifier(llm):
            return create_safety_classifier(llm)
        safety_classifier = wrapped_create_safety_classifier(llm)

    # 替换所有intention_recognition相关的创建函数
    intention_recognition_classifier = None
    detailed_intention_recognition_classifier = None
    detailed_intention_recognition_missing_score_classifier = None
    detailed_intention_recognition_missing_province_classifier = None
    detailed_intention_recognition_missing_electives_classifier = None
    detailed_intention_recognition_with_fields_classifier = None
    ask_for_info_classifier = None
    gaokao_question_classification_classifier = None
    close_question_classification_classifier = None
    open_question_classification_classifier = None
    score_question_classification_classifier = None
    close_question_detail_classification_classifier = None

    if intention_recognition:
        @time_this("create_intention_recognition_classifier")
        def wrapped_create_intention_recognition_classifier(llm):
            return create_intention_recognition_classifier(llm)
        
        @time_this("create_detailed_intention_recognition_classifier")
        def wrapped_create_detailed_intention_recognition_classifier(llm):
            return create_detailed_intention_recognition_classifier(llm)
        
        @time_this("create_detailed_intention_recognition_missing_score_classifier")
        def wrapped_create_detailed_intention_recognition_missing_score_classifier(llm):
            return create_detailed_intention_recognition_missing_score_classifier(llm)
        
        @time_this("create_detailed_intention_recognition_missing_province_classifier")
        def wrapped_create_detailed_intention_recognition_missing_province_classifier(llm):
            return create_detailed_intention_recognition_missing_province_classifier(llm)
        
        @time_this("create_detailed_intention_recognition_missing_electives_classifier")
        def wrapped_create_detailed_intention_recognition_missing_electives_classifier(llm):
            return create_detailed_intention_recognition_missing_electives_classifier(llm)
        
        @time_this("create_gaokao_question_classification_classifier")
        def wrapped_create_gaokao_question_classification_classifier(llm):
            return create_gaokao_question_classification_classifier(llm)
        
        @time_this("create_ask_for_info_classifier")
        def wrapped_create_ask_for_info_classifier(llm):
            return create_ask_for_info_classifier(llm)
        
        @time_this("create_close_question_classification_classifier")
        def wrapped_create_close_question_classification_classifier(llm):
            return create_close_question_classification_classifier(llm)
        
        @time_this("create_open_question_classification_classifier")
        def wrapped_create_open_question_classification_classifier(llm):
            return create_open_question_classification_classifier(llm)
        
        @time_this("create_score_question_classification_classifier")
        def wrapped_create_score_question_classification_classifier(llm):
            return create_score_question_classification_classifier(llm)
        
        @time_this("create_close_question_detail_classification_classifier")
        def wrapped_create_close_question_detail_classification_classifier(llm):
            return create_close_question_detail_classification_classifier(llm)
        
        # 调用包装后的创建函数
        intention_recognition_classifier = wrapped_create_intention_recognition_classifier(llm)
        detailed_intention_recognition_classifier = wrapped_create_detailed_intention_recognition_classifier(llm)
        detailed_intention_recognition_missing_score_classifier = wrapped_create_detailed_intention_recognition_missing_score_classifier(llm)
        detailed_intention_recognition_missing_province_classifier = wrapped_create_detailed_intention_recognition_missing_province_classifier(llm)
        detailed_intention_recognition_missing_electives_classifier = wrapped_create_detailed_intention_recognition_missing_electives_classifier(llm)
        gaokao_question_classification_classifier = wrapped_create_gaokao_question_classification_classifier(llm)
        ask_for_info_classifier = wrapped_create_ask_for_info_classifier(llm)
        close_question_classification_classifier = wrapped_create_close_question_classification_classifier(llm)
        open_question_classification_classifier = wrapped_create_open_question_classification_classifier(llm)
        score_question_classification_classifier = wrapped_create_score_question_classification_classifier(llm)
        close_question_detail_classification_classifier = wrapped_create_close_question_detail_classification_classifier(llm)

    # 替换filter_generator的创建
    filter_generator = None
    if filter_generation:
        @time_this("create_filter_generator")
        def wrapped_create_filter_generator(llm):
            return create_filter_generator(llm)
        filter_generator = wrapped_create_filter_generator(llm)

    # 替换university_score_classifier的创建
    university_score_classifier = None
    if university_score_classification:
        @time_this("create_university_score_classifier")
        def wrapped_create_university_score_classifier(llm):
            return create_university_score_classifier(llm)
        university_score_classifier = wrapped_create_university_score_classifier(llm)

    # 替换subject_requirement_classifier的创建
    subject_requirement_classifier = None
    if subject_requirement:
        @time_this("create_subject_requirement_classifier")
        def wrapped_create_subject_requirement_classifier(llm):
            return create_subject_requirement_classifier(llm)
        subject_requirement_classifier = wrapped_create_subject_requirement_classifier(llm)

    # 替换rewrite相关的创建函数
    rewrite_generator = None
    intercept_generator = None
    summary_generator = None
    if rewrite:
        @time_this("create_rewrite_generator")
        def wrapped_create_rewrite_generator(llm):
            return create_rewrite_generator(llm)
        
        @time_this("create_intercept_generator")
        def wrapped_create_intercept_generator(llm):
            return create_intercept_generator(llm)
        
        @time_this("create_summary_generator") 
        def wrapped_create_summary_generator(llm):
            return create_summary_generator(llm)
        
        rewrite_generator = wrapped_create_rewrite_generator(llm)
        intercept_generator = wrapped_create_intercept_generator(llm)
        summary_generator = wrapped_create_summary_generator(llm)

    # 替换aggregation_generator的创建
    aggregation_generator = None
    if rewrite:
        @time_this("create_aggregation_generator")
        def wrapped_create_aggregation_generator(llm):
            return create_aggregation_generator(llm)
        aggregation_generator = wrapped_create_aggregation_generator(llm)

    # hazard content detection
    @time_this("security_check_node")
    async def security_check_node(state: agentState):
        print("entering security_check_node...")
        last_message = state["messages"][-1]
        user_input = last_message.content
        print("user_input:", user_input)
        if safety_classifier is not None:
            last_message = state["messages"][-1]
            user_input = last_message.content
            with time_block("llm_call_safety_classifier"):  # 添加time_block包装LLM调用
                safety_res = await safety_classifier.ainvoke({"user_input": user_input})
            if  safety_res =="1":
                last_message.additional_kwargs["safety"] = "存在隐藏风险"
                return {"messages": [last_message], "user_input":user_input}
        return {"messages": [], "user_input":user_input}
    
    @time_this("state_trace_node")
    async def state_trace_node(state: agentState, writer: StreamWriter):
        """
        状态追踪节点：负责在rewrite前提取和检测各类字段
        只使用filter_generator和intercept_generator进行LLM调用，其余逻辑基于提取的字段进行
        """
        writer("正在优化用户问题以更好匹配信息…")
        print("entering state_trace_node...")
        last_message = state["messages"][-1]
        if not isinstance(last_message, HumanMessage):
            return {"messages": [], "user_input": state["user_input"]}
            
        user_input = last_message.content
        private_info = state["private_info"]
        
        # 1. 调用filter_generator获取完整的字段提取结果
        with time_block("llm_call_filter_generator"):
            filter_result = await filter_generator.ainvoke({"user_input": user_input})
        print("filter_result:", filter_result)
        
        # 2. 使用统一函数提取所有字段
        fields = extract_all_fields_from_filter(filter_result)
        print("提取的字段:", fields)
        
        # 3. 使用RedisAccessor进行字段更新
        redis_accessor = FactoryRegistry.get_redis_accessor(private_info)
        info_msgs = ""
        
        # 4. 更新提取的所有字段到Redis
        fields_to_update = {}
        
        # 初始化embedding_tasks，避免"referenced before assignment"错误
        embedding_tasks = []
                
        # 8. 保存其他查询信息（偏好）
        if fields["query_text"]:
            # 原有代码保留
            query_texts = []
            for text, weight in fields["query_text"]:
                query_texts.append(f"{text},{weight}")
            fields_to_update["preferences"] = " ".join(query_texts)
            
            # 添加偏好关键词任务
            for idx, (text, weight) in enumerate(fields["query_text"]):
                embedding_tasks.append((f"preference_{idx}", text, weight))
        
        # 更新学校信息
        if fields["school"]:
            fields_to_update["school"] = fields["school"]
        
        # 更新专业信息
        if fields["major"]:
            fields_to_update["major"] = fields["major"]
            # 添加专业作为最高权重的任务
            embedding_tasks.append(("major", fields["major"], 2.0))
        
        # 更新年份信息
        if fields["year"]:
            fields_to_update["year"] = fields["year"]
        
        # 5. 校验并更新省份信息
        if fields["province_id"]:
            if isinstance(fields["province_id"], int):
                fields_to_update["province_id"] = str(fields["province_id"])
            else:
                fields_to_update["province_id"] = fields["province_id"]
        
        # 6. 校验并更新分数信息 - 改进处理逻辑
        if fields["score"]:
            try:
                # 处理可能的多种分数格式
                score_str = str(fields["score"])
                # 去掉可能的非数字字符
                score_str = ''.join(c for c in score_str if c.isdigit())
                if score_str:  # 确保提取出的字符串不为空
                    score_int = int(score_str)
                    province_str = redis_accessor.get_field("province_id") or "0"
                    try:
                        province_int = int(province_str)
                    except Exception:
                        province_int = 0
                        
                    if not check_score_valid(score_int, province_int):
                        info_msgs += ";分数信息非法"
                    else:
                        fields_to_update["score"] = str(score_int)
                        if check_score_low(score_int, province_int):
                            info_msgs += ";分数过低"
                else:
                    print("无法从分数字符串中提取有效数字")
            except Exception as e:
                print(f"分数校验错误: {e}")
        
        # 7. 校验并更新选科信息
        if fields["subjects"]:
            subjects_list = fields["subjects"]
            province_str = redis_accessor.get_field("province_id") or "0"
            try:
                province_int = int(province_str)
            except Exception:
                province_int = 0
                
            if not check_elective_subjects_valid(subjects_list, province_int):
                info_msgs += ";选考信息非法"
            else:
                fields_to_update["elective_subjects"] = ",".join(subjects_list)
                
        # 一次性更新所有字段
        redis_accessor.update_multiple_fields(fields_to_update)
        
        # 启动异步计算 (即使embedding_tasks为空也安全调用)
        if embedding_tasks:
            print(f"启动异步向量计算，任务数: {len(embedding_tasks)}")
        else:
            print("没有需要计算的向量任务")
        redis_accessor.start_async_embedding_calculation(embedding_tasks)
        
        # 9. 检查所有必要字段
        required_keys = ["score", "province_id", "elective_subjects"]
        redis_info = {key: redis_accessor.get_field(key) for key in required_keys}
        missing_keys = [key for key in required_keys if not redis_info.get(key)]
        
        if "province_id" in missing_keys:
            info_msgs += ";缺少省份信息"
        if "score" in missing_keys:
            info_msgs += ";缺少分数信息"
        if "elective_subjects" in missing_keys:
            info_msgs += ";缺少选考信息"
    
        intercept_result = "否"  # 默认不拦截
        # 10. 检查是否需要重写
        if not fields["school"] and not fields["major"] and not fields["year"] and not fields["province_id"] and not fields["score"] and not fields["subjects"]:
            if intercept_generator is not None:
                with time_block("llm_call_intercept_generator"):
                    intercept_result = await intercept_generator.ainvoke({"user_input": user_input})
        
        # 如果是社交型对话或消息历史少于2条，不需要重写
        needs_rewrite = len(state["messages"]) > 2
        
        # 11. 设置路由标记
        if intercept_result == "是":
            last_message.additional_kwargs["hello"] = "社交型对话"
            return {"messages": [last_message], "user_input": user_input}
        elif not needs_rewrite:
            # 如果不需要重写，设置"hello"标记
            last_message.additional_kwargs["hello"] = "不需要重写"
            return {"messages": [last_message], "user_input": user_input}
        
        # 12. 如果存在任何错误或警告信息，设置到消息中
        if info_msgs:
            last_message.additional_kwargs["info"] = info_msgs
            
        # 13. 返回处理结果
        return {"messages": [], "user_input": user_input}

    @time_this("rewrite_node")
    async def rewrite_node(state: agentState):
        print("entering rewrite_node...")
        if rewrite_generator is not None:    
            last_message = state["messages"][-1]
            user_input = last_message.content
            if len(state["messages"]) > 10:
                history = get_all_user_inputs(state["messages"][-11:])
            else:
                history = get_all_user_inputs(state["messages"])
            # history = get_all_user_inputs(state["messages"])
            print('HHHHHHHHH')
            print(user_input)
            print(history) 

            with time_block("llm_call_rewrite_generator"):
                rewrite_user_input = await rewrite_generator.ainvoke({"history":history, "user_input": user_input})
            print("rewrite_user_input:",rewrite_user_input)

            if rewrite_user_input:
                # aggregation_res = await aggregation_generator.ainvoke({"rewrites": rewrite_user_input,"user_input": user_input})
                # 提取####后的内容
                match = re.search(r"####\s*(.*?)$", rewrite_user_input, re.DOTALL)
                rewrite_res = match.group(1).strip() if match else rewrite_user_input
                print("rewrite_res",rewrite_res)
            
            last_message.content = rewrite_res
            return {"messages": [last_message], "user_input": rewrite_res}
        else:
            return {"messages": [], "user_input": state["messages"][-1].content}
    
        # 检查重写结果与Redis信息一致性的节点
    
    @time_this("check_rewrite_consistency_node")
    async def check_rewrite_consistency_node(state: agentState):
        """
        检查 rewrite 后的结果中提取的信息是否与 Redis 中存储的信息一致
        如果不一致，使用正则表达式替换不一致的部分
        """
        print("entering check_rewrite_consistency_node...")
        last_message = state["messages"][-1]
        user_input = last_message.content
        private_info = state["private_info"]
        
        # 获取 Redis 中存储的信息
        redis_accessor = FactoryRegistry.get_redis_accessor(private_info)
        redis_school = redis_accessor.get_field("school")
        redis_major = redis_accessor.get_field("major")
        redis_province = redis_accessor.get_field("province_id")
        redis_score = redis_accessor.get_field("score")
        redis_subjects = redis_accessor.get_field("elective_subjects")
        redis_year = redis_accessor.get_field("year")
        
        # 仅当 Redis 中的字段有值时进行检查
        fields_to_check = {}
        if redis_school and redis_school != "无":
            fields_to_check["school"] = redis_school
        if redis_major and redis_major != "无":
            fields_to_check["major"] = redis_major
        if redis_province:
            # 省份可能是ID，需要转换为名称
            try:
                province_id = int(redis_province)
                province_name = get_province_name(province_id)
                fields_to_check["province"] = province_name
            except:
                fields_to_check["province"] = redis_province
        if redis_score:
            fields_to_check["score"] = redis_score
        if redis_subjects:
            fields_to_check["subjects"] = redis_subjects
        if redis_year:
            fields_to_check["year"] = redis_year
        
        # 如果没有需要检查的字段，直接返回
        if not fields_to_check:
            return {"messages": [], "user_input": user_input}
                
        # 使用 filter_generator 从 rewrite 后的文本中提取信息
        with time_block("llm_call_filter_generator"):
            filter_result = await filter_generator.ainvoke({"user_input": user_input})
        print("rewrite filter_result:", filter_result)
        
        # 使用统一函数提取所有字段
        fields = extract_all_fields_from_filter(filter_result)
        print("提取的字段:", fields)
        
        # 构建rewrite_fields字典
        rewrite_fields = {}
        if fields["school"]:
            rewrite_fields["school"] = fields["school"]
        if fields["major"]:
            rewrite_fields["major"] = fields["major"]
        if fields["year"]:
            rewrite_fields["year"] = fields["year"]
        if fields["province"]:
            rewrite_fields["province"] = fields["province"]
        if fields["score"]:
            rewrite_fields["score"] = str(fields["score"])  # 确保转为字符串进行比较
        if fields["subjects"]:
            if isinstance(fields["subjects"], list):
                rewrite_fields["subjects"] = ",".join(fields["subjects"])
            else:
                rewrite_fields["subjects"] = fields["subjects"]
        
        # 比较并替换不一致的字段
        modified_input = user_input
        modified = False
        
        for field_name, redis_value in fields_to_check.items():
            # 如果rewrite后的结果中这个字段不存在，或者与redis中的值一致，则不进行替换
            if field_name not in rewrite_fields or rewrite_fields[field_name] == redis_value:
                continue
                
            # 如果存在不一致，使用正则表达式替换
            rewrite_value = rewrite_fields[field_name]
            print(f"字段 {field_name} 不一致: Redis={redis_value}, Rewrite={rewrite_value}")
            
            # 根据字段类型使用不同的正则表达式模式
            if field_name == "school":
                # 替换学校名称 - 不使用\b边界标记
                pattern = re.escape(rewrite_value)
                result, count = re.subn(pattern, redis_value, modified_input)
                if count > 0:
                    print(f"替换学校名称: 将 '{rewrite_value}' 替换为 '{redis_value}'，替换次数: {count}")
                    modified_input = result
                    modified = True
                else:
                    print(f"未找到匹配项: '{rewrite_value}'")
            elif field_name == "major":
                # 替换专业名称
                pattern = re.escape(rewrite_value)
                result, count = re.subn(pattern, redis_value, modified_input)
                if count > 0:
                    print(f"替换专业名称: 将 '{rewrite_value}' 替换为 '{redis_value}'，替换次数: {count}")
                    modified_input = result
                    modified = True
                else:
                    print(f"未找到匹配项: '{rewrite_value}'")
            elif field_name == "province":
                # 替换省份名称
                pattern = f"{re.escape(rewrite_value)}(?:省|市)?"
                result, count = re.subn(pattern, redis_value, modified_input)
                if count > 0:
                    print(f"替换省份名称: 将 '{rewrite_value}' 替换为 '{redis_value}'，替换次数: {count}")
                    modified_input = result
                    modified = True
                else:
                    print(f"未找到匹配项: '{rewrite_value}'")
            elif field_name == "score":
                # 替换分数
                pattern = f"{re.escape(rewrite_value)}(?:分)?"
                result, count = re.subn(pattern, redis_value, modified_input)
                if count > 0:
                    print(f"替换分数: 将 '{rewrite_value}' 替换为 '{redis_value}'，替换次数: {count}")
                    modified_input = result
                    modified = True
                else:
                    print(f"未找到匹配项: '{rewrite_value}'")
            elif field_name == "subjects":
                # 选科信息替换
                pattern = re.escape(rewrite_value)
                result, count = re.subn(pattern, redis_value, modified_input)
                if count > 0:
                    print(f"替换选科信息: 将 '{rewrite_value}' 替换为 '{redis_value}'，替换次数: {count}")
                    modified_input = result
                    modified = True
                else:
                    print(f"未找到匹配项: '{rewrite_value}'")
            elif field_name == "year":
                # 替换年份
                pattern = f"{re.escape(rewrite_value)}(?:年)?"
                result, count = re.subn(pattern, redis_value, modified_input)
                if count > 0:
                    print(f"替换年份: 将 '{rewrite_value}' 替换为 '{redis_value}'，替换次数: {count}")
                    modified_input = result
                    modified = True
                else:
                    print(f"未找到匹配项: '{rewrite_value}'")
        
        # 如果进行了修改，更新last_message的内容
        if modified:
            print(f"Rewrite结果已修改: {modified_input}")
            last_message.content = modified_input
        
        # 从redis accessor中获取必要字段
        school = fields["school"]
        major = fields["major"]
        # 检查实体是否存在
        school_exists = entity_manager.school_exists(school) if school else False
        major_exists = entity_manager.major_exists(major) if major else False
        
        # 保存实体存在性检查结果到消息中
        last_message.additional_kwargs["entity_exists"] = {
            "school_exists": school_exists,
            "major_exists": major_exists
        }
    
        return {"messages": [last_message], "user_input": modified_input}
    
    @time_this("intention_recognition_node")
    async def intention_recognition_node(state: agentState,writer: StreamWriter):
        writer("正在识别用户意图…")
        print("entering intention_recognition_node...")
        if intention_recognition_classifier is not None:
            last_message = state["messages"][-1]
            user_input = last_message.content
            print("len(state['messages']):", len(state["messages"]))
    
            # 原有意图识别
            with time_block("llm_call_intention_recognition_classifier"):
                intention_res = await intention_recognition_classifier.ainvoke({"user_input": user_input})

            if "否" in intention_res:
                # 原有逻辑：不需要检索
                last_message.additional_kwargs["retriever"] = "不需要检索"
    
            elif "是" in intention_res:
                # 使用last_message中entity_exists判断结果，避免重复检查
                entity_exists = last_message.additional_kwargs.get("entity_exists", {})
                school_exists = entity_exists.get("school_exists", False)
                major_exists = entity_exists.get("major_exists", False)
                
                # 如果additional_kwargs中没有entity_exists，则使用RedisAccessor获取信息
                if not entity_exists:
                    # 从Redis获取学校和专业信息
                    private_info = state["private_info"]
                    redis_accessor = FactoryRegistry.get_redis_accessor(private_info)
                    school = redis_accessor.get_field("school")
                    major = redis_accessor.get_field("major")
                    
                    # 检查学校和专业是否存在
                    school_exists = entity_manager.school_exists(school) if school else False
                    major_exists = entity_manager.major_exists(major) if major else False
                
                print("school_exists:", school_exists)
                print("major_exists:", major_exists)
                
                if major_exists or school_exists:
                    if major_exists and not school_exists:
                        with time_block("llm_call_gaokao_question_classification_classifier"):
                            close_question_detail_classification_classifier_res = await close_question_detail_classification_classifier.ainvoke({"user_input": user_input})                 
                        print("close_question_detail_classification_classifier_res:", close_question_detail_classification_classifier_res)
                        if close_question_detail_classification_classifier_res == "1":
                            if last_message.additional_kwargs.get("info"):
                                # info字段已由state_trace_node设置
                                pass
                            else:
                                # 如果没有info字段，则需要检查是否需要检索
                                # 检查Redis中的必要字段
                                private_info = state["private_info"]
                                redis_accessor = FactoryRegistry.get_redis_accessor(private_info)
                                required_keys = ["score", "province_id", "elective_subjects"]
                                missing_keys = [key for key in required_keys if not redis_accessor.get_field(key)]
                                
                                if not missing_keys:
                                    last_message.additional_kwargs["retriever"] = "需要专门检索"
                                else:
                                    last_message.additional_kwargs["retriever"] = "不需要检索"
                            
                            return {"messages": [last_message]}
                        elif close_question_detail_classification_classifier_res == "2":
                            pass
                    else:
                        pass
                    with time_block("llm_call_gaokao_question_classification_classifier"):
                        close_question_classification_classifier_res = await close_question_classification_classifier.ainvoke({"user_input": user_input})
                    print("close_question_classification_classifier_res:", close_question_classification_classifier_res)
                    if close_question_classification_classifier_res == "1":
                        # 选科要求
                        last_message.additional_kwargs["retriever"] = "需要选科要求检索"
                        print("选科要求检索")
                        
                    elif close_question_classification_classifier_res == "2":
                        contains_average = bool(re.search("平均", user_input))
                        contains_highest = bool(re.search("最高", user_input))
                        combined_field = contains_average or contains_highest
                        if combined_field:
                            info = ""
                            if contains_average:
                                info += "平均分或平均位次"
                            if contains_highest:
                                info += "最高分或最高位次"
                            last_message.additional_kwargs["not_support_function"] = f"不支持的功能：{info}"
                            last_message.additional_kwargs["retriever"] = "需要分数线检索"
                        else:
                            last_message.additional_kwargs["retriever"] = "需要分数线检索"
                    elif close_question_classification_classifier_res == "3":
                        contains_average = bool(re.search("平均", user_input))
                        contains_highest = bool(re.search("最高", user_input))
                        combined_field = contains_average or contains_highest
                        if combined_field:
                            info = ""
                            if contains_average:
                                info += "平均分或平均位次"
                            if contains_highest:
                                info += "最高分或最高位次"
                            last_message.additional_kwargs["not_support_function"] = f"不支持的功能：{info}"
                            last_message.additional_kwargs["retriever"] = "需要选课与分数线检索"
                        last_message.additional_kwargs["retriever"] = "需要选课与分数线检索"
                        print("需要选课与分数线检索")
                    elif close_question_classification_classifier_res == "4":
                        last_message.additional_kwargs["retriever"] = "不需要检索"
                        print("不需要检索")
                    else:
                        pass         
                else:
                    with time_block("llm_call_gaokao_question_classification_classifier"):
                        open_question_classification_classifier_res = await open_question_classification_classifier.ainvoke({"user_input": user_input})
                    print("open_question_classification_classifier_res:", open_question_classification_classifier_res)
                    if open_question_classification_classifier_res == "1":
                        if last_message.additional_kwargs.get("info"):
                            pass
                        else:
                            # 如果没有info字段，则需要检查是否需要检索
                            # 检查Redis中的必要字段
                            private_info = state["private_info"]
                            redis_accessor = FactoryRegistry.get_redis_accessor(private_info)
                            required_keys = ["score", "province_id", "elective_subjects"]
                            missing_keys = [key for key in required_keys if not redis_accessor.get_field(key)]
                            
                            if not missing_keys:
                                last_message.additional_kwargs["retriever"] = "需要专门检索"
                            else:
                                last_message.additional_kwargs["retriever"] = "不需要检索"
                    elif open_question_classification_classifier_res == "2":
                        last_message.additional_kwargs["retriever"] = "不需要检索"
            return {"messages": [last_message]}             
        return {"messages": []}

    @time_this("designed_retriever_node")
    async def designed_retriever_node(state: agentState, writer: StreamWriter):
        writer("正在检索相关信息以优化回答…")
        print('designed retriever using redis keywords')
        db_manager = DatabaseManager()

        user_input = state["messages"][-1].content
        
        private_info = state["private_info"]
        # 使用 RedisAccessor 来获取 Redis 中存储的关键词
        redis_accessor = FactoryRegistry.get_redis_accessor(private_info)
        score_str = redis_accessor.get_field("score")
        province_str = redis_accessor.get_field("province_id")
        subjects_str = redis_accessor.get_field("elective_subjects")
        
        score = int(score_str) if score_str and score_str.isdigit() else None
        province = int(province_str) if province_str and province_str.isdigit() else None
        
        # 处理选科信息
        subjects = []
        if subjects_str:
            if subjects_str.strip().startswith('[') and subjects_str.strip().endswith(']'):
                try:
                    subjects = ast.literal_eval(subjects_str)
                except Exception as e:
                    print(f"选科解析错误 (列表格式): {e}")
            elif ',' in subjects_str:
                subjects = [s.strip() for s in subjects_str.split(',')]
                subjects = [s for s in subjects if s]  # 过滤空字符串
            else:
                subjects = [subjects_str.strip()] if subjects_str.strip() else []
        
        print(f"从 redis 获取到关键词：score={score}, province={province}, subjects={subjects}")        
        year_str = redis_accessor.get_field("year")
        year = int(year_str) if year_str and year_str.isdigit() else 2024
        
        # 定义空的查询列表和向量化查询列表
        query_text_list = []
        vectorized_query_text_list = []
        
        # 修改designed_retriever_node函数中的向量处理
        with time_block("designed_retriever_embeddings_wait"):
            embedding_status = redis_accessor.check_embedding_status()
            if embedding_status in ["pending", "processing", "completed"]:
                print("检测到向量计算任务，等待完成...")
                embeddings_data = redis_accessor.get_embeddings()
                
                if embeddings_data and len(embeddings_data) > 0:
                    print(f"成功获取 {len(embeddings_data)} 个预计算向量")
                    # 构建向量化查询列表
                    for text, weight, vector in embeddings_data:
                        query_text_list.append((text, weight))
                        vectorized_query_text_list.append((vector, weight))
                    print(f"添加了 {len(vectorized_query_text_list)} 个向量到查询列表")
                else:
                    print("未找到预计算向量或返回为空，使用默认检索")
        
        # 使用向量化搜索，即使向量为空
        print("使用向量化搜索方法")
        retriever_dict = db_manager.search_with_filters_vectorized(
            year, province, score, vectorized_query_text_list, subjects, top_k=30
        )
        
        # 其余代码保持不变
        print("search_with_filters_vectorized result:", retriever_dict)
        
        # 检查搜索结果是否为空
        if (isinstance(retriever_dict, dict) and
            any(len(retriever_dict.get(seg, [])) == 0 for seg in ["可冲击", "较稳妥", "可保底"])):
            print("分层搜索结果为空，使用备选搜索")
            
            # 使用向量化备选搜索，即使向量为空
            print("使用向量化备选搜索")
            overall_results = db_manager.search_without_segmentation_vectorized(
                year, province, score, vectorized_query_text_list, subjects, top_k=30
            )
                
            if query_text_list is None or len(query_text_list) == 0:
                # 当查询文本为空时，跳过重排序直接使用原始结果
                print("查询文本为空，使用用户原始输入进行重排序")
                reranker = CustomReranker()
                rerank_results = reranker.rerank(user_input, overall_results, top_k=9)
                final_results = [r for r, _ in rerank_results]
            else:
                # 有查询文本时进行重排序
                query_text = " ".join([text for text, _ in query_text_list])
                print(f"备用搜索使用查询文本进行重排序: '{query_text}'")
                reranker = CustomReranker()
                rerank_results = reranker.rerank(query_text, overall_results, top_k=9)
                final_results = [r for r, _ in rerank_results]
            
            # 关闭数据库连接并返回结果
            db_manager.close()
            last_message = state["messages"][-1]
            last_message.additional_kwargs["retriever"] = "高分/低分定制"
            
            # 每个志愿开头加上编号
            for i, r in enumerate(final_results):
                final_results[i] = f"第{i+1}志愿: {r}"
                
            return {
                "messages": [
                    SystemMessage(content="\n".join(final_results))
                ]
            }
        
        # 处理正常分层结果
        rerank_dict = {}
        for seg in ["可冲击", "较稳妥", "可保底"]:
            items = retriever_dict.get(seg, [])
            
            if query_text_list is None or len(query_text_list) == 0:
                print(f"查询文本为空，使用用户原始输入进行{seg}重排序")
                reranker = CustomReranker()
                rerank_dict[seg] = reranker.rerank(user_input, items, top_k=5)
            else:
                # 有查询文本时进行重排序
                query_text = " ".join([text for text, _ in query_text_list])
                print(f"使用查询文本进行{seg}重排序: '{query_text}'")
                reranker = CustomReranker()
                rerank_dict[seg] = reranker.rerank(query_text, items, top_k=5)
        
        # 生成最终结果
        final_output = {"可冲击": [], "较稳妥": [], "可保底": []}
        for seg in ["可冲击", "较稳妥", "可保底"]:
            for r, _sc in rerank_dict[seg]:
                final_output[seg].append(r)
        
        # 生成志愿列表
        stable_list = final_output["较稳妥"]
        impact_list = final_output["可冲击"]
        fallback_list = final_output["可保底"]
        
        # 半随机生成1-9志愿排序
        random.shuffle(stable_list)
        random.shuffle(impact_list)
        random.shuffle(fallback_list)
        
        volunteer_list = [""]
        for i, item in enumerate(impact_list[:3] + stable_list[:3] + fallback_list[:3]):
            if i < 3:
                label = "【可冲击】"
            elif i < 6:
                label = "【较稳妥】"
            else:
                label = "【可保底】"
            volunteer_list.append(f"第{i+1}志愿: {label}{item} ")
        
        print("重排序后志愿列表:", volunteer_list)
        db_manager.close()
        
        return {
            "messages": [
                SystemMessage(content="\n".join(volunteer_list))
            ]
        }
    
    @time_this("combined_retriever_node") 
    async def combined_retriever_node(state: agentState, writer: StreamWriter):
        writer("正在综合检索相关信息以优化回答…")
        print('combined retriever for both score and subject requirements')
        db_manager = DatabaseManager()
        
        # 获取当前用户输入
        user_input = state["messages"][-1].content
        private_info = state["private_info"]
        last_message = state["messages"][-1]
    
        # 检查additional_kwargs中的info字段
        if last_message.additional_kwargs.get("info"):
            info = last_message.additional_kwargs.get("info")
            if "分数信息非法" in info or "选考信息非法" in info:
                return {"messages": [last_message]}
                
        # 使用RedisAccessor获取存储的信息
        redis_accessor = FactoryRegistry.get_redis_accessor(private_info)
        
        # 获取学校和专业信息
        university = redis_accessor.get_field("school")
        major = redis_accessor.get_field("major")
        year = redis_accessor.get_field("year")
        province_id = redis_accessor.get_field("province_id")
        
        # 获取省份名称
        province = ""
        if province_id:
            try:
                province_int = int(province_id)
                province = get_province_name(province_int)
            except Exception:
                province = province_id
                
        # 如果未提供年份，使用当前年份
        if not year or year == "无":
            year = "2024"  # 默认年份为字符串形式
    
        print("以下是选科/分数线查询条件：")
        print("university:", university)
        print("major:", major)
        print("year:", year)
        print("province:", province)
    
        # 处理大学名称和专业名称为"无"的情况
        if university == "无":
            university = None
        if major == "无":
            major = None
            
        # 确保年份为字符串类型
        year_str = str(year) if year else None
        
        # 初始化空向量列表
        vectorized_query_text_list = []
        
        # 获取向量嵌入
        with time_block("combined_retriever_embeddings_wait"):
            embedding_status = redis_accessor.check_embedding_status()
            if embedding_status in ["pending", "processing", "completed"]:
                print("检测到向量计算任务，等待完成...")
                embeddings_data = redis_accessor.get_embeddings()
                
                if embeddings_data:
                    print(f"成功获取 {len(embeddings_data)} 个预计算向量")
                    # 准备向量化查询列表
                    for text, weight, vector in embeddings_data:
                        vectorized_query_text_list.append((vector, weight))
    
        # 修改：检查是否至少有一个查询条件（大学名称或专业名称）
        has_university = university is not None
        has_major = major is not None
        
        if has_university or has_major:  # 只要有一个条件即可查询
            # 始终使用向量化搜索，即使向量为空
            print("使用向量化综合查询")
            combined_results = db_manager.search_combined_info_vectorized(
                year=year_str,
                university=university,  # 可以为None
                vectorized_query_texts=vectorized_query_text_list,
                major=major,  # 可以为None
                province=province,
                top_k=10
            )
            
            # 构建header，根据实际提供的条件
            parts = []
            if university:
                parts.append(f"{university}")
            if major:
                parts.append(f"{major}专业")
            header = f"为您查询到{', '.join(parts)}，{year}年的综合信息："
            
            content_lines = [header]
            if combined_results:
                for result in combined_results:
                    content_lines.append(str(result))
            else:
                content_lines.append("未找到相关信息。")
                
            content = "\n".join(content_lines)
            db_manager.close()
            return {"messages": [SystemMessage(content=content)]}
        
        # 如果没有找到大学和专业信息
        content = "未能识别您查询的信息，请提供明确的大学名称或专业名称。"    
        db_manager.close()
        return {"messages": [SystemMessage(content=content)]}
 
    # 查询大学分数线信息
    @time_this("university_score_retriever_node")
    async def university_score_retriever_node(state: agentState):
        print('university score retriever')
        return await university_score_subject_requirement_criteria_func(state, "university_score")    

    @time_this("subject_requirement_retriever_node")
    async def subject_requirement_retriever_node(state: agentState):
        print('subject requirement retriever')
        return await university_score_subject_requirement_criteria_func(state, "subject_requirement")
    
    @time_this("university_score_subject_requirement_criteria_func")
    async def university_score_subject_requirement_criteria_func(state: agentState, type: str):
        db_manager = DatabaseManager()
        
        # 获取当前用户输入
        user_input = state["messages"][-1].content
        private_info = state["private_info"]
        last_message = state["messages"][-1]
    
        # 检查info字段
        if last_message.additional_kwargs.get("info"):
            info = last_message.additional_kwargs.get("info")
            if "分数信息非法" in info or "选考信息非法" in info:
                return {"messages": [last_message]}
                
        # 从Redis获取信息
        redis_accessor = FactoryRegistry.get_redis_accessor(private_info)
        
        # 获取学校和专业信息
        university = redis_accessor.get_field("school")
        major = redis_accessor.get_field("major")
        year = redis_accessor.get_field("year")
        province_id = redis_accessor.get_field("province_id")
        
        # 获取省份名称
        province = ""
        if province_id:
            try:
                province_int = int(province_id)
                province = get_province_name(province_int)
            except Exception:
                province = province_id
                
        # 如果未提供年份，使用当前年份
        if not year or year == "无":
            year = "2024"  # 默认年份为字符串形式
    
        print("以下是选科/分数线查询条件：")
        print("university:", university)
        print("major:", major)
        print("year:", year)
        print("province:", province)
    
        # 处理学校和专业名称
        if university == "无":
            university = None
        if major == "无":
            major = None
            
        # 确保年份为字符串类型
        year_str = str(year) if year else None
    
        # 初始化变量
        score_results = None
        subject_results = None
        vectorized_query_text_list = []
        
        # 获取向量嵌入
        with time_block("university_score_retriever_embeddings_wait"):
            embedding_status = redis_accessor.check_embedding_status()
            if embedding_status in ["pending", "processing", "completed"]:
                print("检测到向量计算任务，等待完成...")
                embeddings_data = redis_accessor.get_embeddings()
                
                if embeddings_data:
                    print(f"成功获取 {len(embeddings_data)} 个预计算向量")
                    # 准备向量化查询列表
                    for text, weight, vector in embeddings_data:
                        vectorized_query_text_list.append((vector, weight))
    
        # 修改：检查是否至少有一个查询条件（大学名称或专业名称）
        has_university = university is not None
        has_major = major is not None
        
        if has_university or has_major:  # 只要有一个条件即可查询
            if type == 'university_score':
                # 始终使用向量化搜索，即使向量为空
                print("使用向量化分数线查询")
                score_results = db_manager.search_university_scores_vectorized(
                    year=year_str,
                    university=university,  # 可以为None
                    vectorized_query_texts=vectorized_query_text_list,
                    major=major,  # 可以为None
                    province=province,
                    top_k=10
                )
                
                # 构建header，根据实际提供的条件
                parts = []
                if university:
                    parts.append(f"{university}")
                if major:
                    parts.append(f"{major}专业")
                header = f"为您查询到{', '.join(parts)}，{year}年的分数线信息："
            
            elif type == 'subject_requirement':
                # 始终使用向量化搜索，即使向量为空
                print("使用向量化选科要求查询")
                subject_results = db_manager.search_subject_requirement_vectorized(
                    year=year_str,
                    university=university,  # 可以为None
                    vectorized_query_texts=vectorized_query_text_list,
                    major=major,  # 可以为None
                    province=province,
                    top_k=10
                )
                
                # 构建header，根据实际提供的条件
                parts = []
                if university:
                    parts.append(f"{university}")
                if major:
                    parts.append(f"{major}专业")
                header = f"为您查询到{', '.join(parts)}，{year}年的选科要求信息："
             
            content_lines = [header]
            
            if type == 'university_score':
                content_lines.append("## 分数线信息：")
                if score_results:
                    for result in score_results:
                        content_lines.append(str(result))
                else:
                    content_lines.append("未找到分数线信息。")
            else:  # subject_requirement
                content_lines.append("## 选科要求信息：")
                if subject_results:
                    for result in subject_results:
                        content_lines.append(str(result))
                else:
                    content_lines.append("未找到选科要求信息。")
            
            content = "\n".join(content_lines)
            db_manager.close()
            return {"messages": [SystemMessage(content=content)]}
        
        # 如果没有找到大学或专业信息
        query_type = "专业" if major else "大学"
        content = f"未能识别您查询的{query_type}信息，请提供明确的大学或专业名称。"    
        db_manager.close()
        return {"messages": [SystemMessage(content=content)]}

    # 修改agent_node函数相关部分
    @time_this("agent_node")
    async def agent_node(state: agentState, config: RunnableConfig, writer: StreamWriter):
        writer("准备生成最终回答…")
        messages = state["messages"][:]
        last_message = state["messages"][-1]
        private_info = state["private_info"]
        redis_accessor = FactoryRegistry.get_redis_accessor(private_info)

        # 检查是否为流式调用
        is_streaming = config.get("stream", False) if config else False
    
        # 获取用户基本信息（一次性获取避免重复访问Redis）
        user_score = redis_accessor.get_field("score") or "未提供"
        user_subjects = redis_accessor.get_field("elective_subjects") or "未提供"
        province_id_str = redis_accessor.get_field("province_id")
        user_province = get_province_name(int(province_id_str)) if province_id_str and province_id_str.isdigit() else "未提供"
    
        # safety检查保持不变
        if (isinstance(last_message, HumanMessage)
            and last_message.additional_kwargs.get("safety") is not None):
            print("----safty problem----\n")
            hint_message = SystemMessage(
                content=generate_safety_prompt()
            )
            messages.append(hint_message)
    
        # 检查是否是分数线查询结果，但包含不支持的功能标记
        if (len(messages) > 1 and 
            isinstance(messages[-1], SystemMessage) and 
            messages[-2].additional_kwargs.get("retriever") == "需要分数线检索" and
            messages[-2].additional_kwargs.get("not_support_function") is not None):
            
            print("----分数线查询+不支持功能----\n")
            not_support_info = messages[-2].additional_kwargs.get("not_support_function")
            
            # 添加用户分数信息
            user_info = f"""## 用户信息
            - 分数：{user_score}
            - 省份：{user_province}
            """
            
            hint_message = SystemMessage(
                content="当前情况是" + not_support_info + generate_not_support_prompt() + "\n" + user_info
            )
            messages.append(hint_message)
        
        # 添加选科要求查询提示
        if (len(messages) > 1 and 
            isinstance(messages[-1], SystemMessage) and 
            messages[-2].additional_kwargs.get("retriever") == "需要选科要求检索"):
            
            print("----选科要求查询----\n")
            
            # 添加用户选科信息
            user_info = f"""## 用户信息
            - 选科：{user_subjects}
            - 省份：{user_province}
            """
            
            hint_message = SystemMessage(
                content=generate_subject_requirement_prompt() + "\n" + user_info
            )
            messages.append(hint_message)
        
        # 添加分数线查询提示
        if (len(messages) > 1 and 
            isinstance(messages[-1], SystemMessage) and 
            messages[-2].additional_kwargs.get("retriever") == "需要分数线检索" and
            not messages[-2].additional_kwargs.get("not_support_function")):
            
            print("----分数线查询----\n")
            
            # 添加用户分数信息
            user_info = f"""## 用户信息
            - 分数：{user_score}
            - 省份：{user_province}
            """
            
            hint_message = SystemMessage(
                content=generate_university_score_prompt() + "\n" + user_info
            )
            messages.append(hint_message)
    
        # 处理复合查询（同时查询分数线和选科要求）
        if (len(messages) > 1 and
            isinstance(messages[-1], SystemMessage) and
            messages[-2].additional_kwargs.get("retriever") == "需要选课与分数线检索"):
            
            print("----选课与分数线查询----\n")
            
            # 检查是否存在不支持的功能
            not_support_info = messages[-2].additional_kwargs.get("not_support_function")
            
            # 添加用户综合信息
            user_info = f"""## 用户信息
            - 分数：{user_score}
            - 选科：{user_subjects}
            - 省份：{user_province}
            """
            
            # 构建提示内容（根据是否存在不支持功能）
            prompt_content = generate_combined_prompt()
            
            if not_support_info:
                prompt_content = "当前情况是" + not_support_info + generate_not_support_prompt() + "\n" + prompt_content
            
            hint_message = SystemMessage(
                content=prompt_content + "\n" + user_info + "\n用户输入为:" + messages[-2].content
            )
            messages.append(hint_message)

        if isinstance(last_message, HumanMessage) and last_message.additional_kwargs.get("info") is not None:
            info = last_message.additional_kwargs.get("info")
            if "非法" in info:
                print("----非法输入----\n", info)
                private_info = state["private_info"]
                redis_accessor = FactoryRegistry.get_redis_accessor(private_info)
                province_str = redis_accessor.get_field("province_id")
                if not province_str:
                    province_str = "未知"
                else:
                    province_str = get_province_name(int(province_str))
                hint_message = SystemMessage(
                content="检测到非法输入，请根据非法信息提示和用户省份提示用户检查信息"+"当前用户省份为"+province_str+"，非法信息包括"+info+generate_wrong_message_prompt()
                )
                messages.append(hint_message)
            elif "缺少" in info:
                hint_message = SystemMessage(
                content="当前缺少的信息有" + info + generate_get_message_prompt()
                )
                messages.append(hint_message)
        
            elif "分数过低" in info:
                # 获取用户省份和分数信息
                private_info = state["private_info"]
                redis_accessor = FactoryRegistry.get_redis_accessor(private_info)
                
                # 获取省份信息
                province_id_str = redis_accessor.get_field("province_id")
                province_id = int(province_id_str) if province_id_str and province_id_str.isdigit() else 0
                province_name = get_province_name(province_id) if province_id != 0 else "未知"
                
                # 获取分数信息
                score_str = redis_accessor.get_field("score")
                user_score = score_str if score_str else "未知"
                
                # 获取2024年最低投档线
                min_threshold = province_score_line_dic.get(province_name, "未知") if province_name != "未知" else "未知"
                
                # 创建包含用户信息的低分提示
                customized_prompt = f"""## 【用户信息】
                省份：{province_name}
                分数：{user_score}
                2024年最低投档线：{min_threshold}
                
                {generate_low_score_prompt()}"""
                
                return {"messages":[AIMessage(content=customized_prompt)]}

        # hint message will disappear in the next round of conversation
        if(len(messages) > 1 and isinstance(messages[-1], SystemMessage)):
            last_2th_message = state["messages"][-2]
            if last_2th_message.additional_kwargs.get("retriever") == "需要专门检索":
                print("----定制化回答----\n")
                hint_message = SystemMessage(
                    content=generate_designed_agent_prompt()
                )
                messages.append(hint_message)
            elif last_2th_message.additional_kwargs.get("retriever") == "高分/低分定制":
                print("----高分/低分定制----\n")
                hint_message = SystemMessage(
                    content=generate_high_or_low_score_agent_prompt()
                )
                messages.append(hint_message)
            else:
                pass
        else:
            pass
        # trunction
        # 根据不同情形选择不同的截断配置
        print("messages before truncation:", messages)
        trunc_config = llm_truncation_config
        last_message = messages[-1] if messages else None
        if last_message:
            if last_message.additional_kwargs.get("hello") == "社交型对话":
                print("社交型对话：保留用户输入")
                trunc_config = TruncationConfig(
                    token_counter=len,
                    max_tokens=1,
                    strategy="last",
                    allow_partial=False
                )
            elif len(messages) >= 2 and (
                messages[-2].additional_kwargs.get("safety") is not None or
                # messages[-2].additional_kwargs.get("not_support_function") is not None or
                messages[-2].additional_kwargs.get("info") is not None
            ):
                print("安全问题、不支持的功能、缺少信息情形：保留用户输入")
                # hint_message 不计入 保留用户输入
                trunc_config = TruncationConfig(
                    token_counter=len,      # 这里按消息条数计算
                    max_tokens=2,
                    strategy="last",
                    allow_partial=False
                )
            elif len(messages) >= 3 and(
                messages[-3].additional_kwargs.get("retriever") == "需要专门检索" or 
                messages[-3].additional_kwargs.get("retriever") == "高分/低分定制"or
                messages[-3].additional_kwargs.get("retriever") == "需要选科要求检索" or
                messages[-3].additional_kwargs.get("retriever") == "需要分数线检索" or
                messages[-3].additional_kwargs.get("retriever") == "需要选课与分数线检索"
            ):
                # 定制化回答情形：保留系统消息、 以及最后一次用户输入
                print("定制化回答情形：保留系统消息、 以及最后一次用户输入")
                trunc_config = TruncationConfig(
                    token_counter=len,
                    max_tokens=3,
                    strategy="last",
                    allow_partial=False
                )
            else:
                trunc_config = TruncationConfig(
                    token_counter=len,
                    max_tokens=3,
                    strategy="last",
                    allow_partial=False
                )
        else:
            pass
        
        if trunc_config:
            windowed_messages = trim_messages(messages, **asdict(trunc_config))
        else:
            windowed_messages = messages

        print("windowed_messages:", windowed_messages)
        writer("正在调用LLM生成回答…")
        # 调用LLM生成回答
        with time_block("llm_call_agent"):
            agent_output = await agent.ainvoke(
                {
                    "user_input": windowed_messages
                },
                config
            )
        
        # 关键修改：如果是流式调用，返回空内容或占位符，避免重复
        if is_streaming:
            print("流式调用中，返回占位符内容")
            return {"messages":[
                AIMessage(
                    content=""
                )
            ]}
        else:
            # 非流式调用，返回完整内容
            return {"messages":[
                AIMessage(
                    content=agent_output
                )
            ]}

    def security_selector(state: agentState) -> Literal["state_trace_node", "agent_node"]:
        last_message = state["messages"][-1]
        if last_message.additional_kwargs.get("safety"):
            return "agent_node"
        return "state_trace_node"
    
    def state_trace_selector(state: agentState) -> Literal["rewrite_node", "agent_node","intention_recognition_node"]:
        last_message = state["messages"][-1]
        if last_message.additional_kwargs.get("hello"):
            if last_message.additional_kwargs.get("hello")=="社交型对话":
                return "agent_node"
            elif last_message.additional_kwargs.get("hello")=="不需要重写":
                return "intention_recognition_node"
        return "rewrite_node"
    
    def intention_recognition_selector(state: agentState):
        last_message = state["messages"][-1]
        retriever_type = last_message.additional_kwargs.get("retriever")
        print(retriever_type)
        if retriever_type == "不需要检索":
            return "agent_node"
        elif retriever_type ==  "需要专门检索":
            return ["designed_retriever_node"]
        elif retriever_type == "需要分数线检索":
            return ["university_score_retriever_node"]
        elif retriever_type == "需要选科要求检索":
            return ["subject_requirement_retriever_node"]
        elif retriever_type == "需要选课与分数线检索":
            return ["combined_retriever_node"]
        else:
            # 如果没有匹配的类型，返回默认节点
            return "agent_node"

    workflow = StateGraph(agentState)
    
    workflow.add_node(security_check_node)
    workflow.add_node(state_trace_node)  # 状态追踪节点
    workflow.add_node(rewrite_node)
    workflow.add_node(check_rewrite_consistency_node)  # 添加一致性检查节点
    workflow.add_node(intention_recognition_node)
    workflow.add_node(designed_retriever_node)
    workflow.add_node(combined_retriever_node)  # 添加新节点
    workflow.add_node(university_score_retriever_node)
    workflow.add_node(subject_requirement_retriever_node)
    workflow.add_node(agent_node)
    
    workflow.add_edge(START, "security_check_node")
    workflow.add_conditional_edges("security_check_node", security_selector)
    workflow.add_conditional_edges("state_trace_node", state_trace_selector)
    workflow.add_conditional_edges("intention_recognition_node", intention_recognition_selector)
    
    workflow.add_edge("rewrite_node", "check_rewrite_consistency_node")
    workflow.add_edge("check_rewrite_consistency_node", "intention_recognition_node")
    workflow.add_edge("designed_retriever_node", "agent_node")
    workflow.add_edge("university_score_retriever_node", "agent_node")
    workflow.add_edge("subject_requirement_retriever_node", "agent_node")
    workflow.add_edge("combined_retriever_node", "agent_node")  # 添加新边
    workflow.add_edge("agent_node", END)
    
    return workflow.compile(checkpointer=checkpointer)