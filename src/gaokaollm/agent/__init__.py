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
from langchain_text_splitters import TextSplitter
from typing_extensions import Optional
import pandas as pd

from src.gaokaollm.agent.config.truncationConfig import TruncationConfig
from src.gaokaollm.agent.config.settings import MYSQL_DB, MYSQL_HOST, MYSQL_PASSWORD, MYSQL_PORT, MYSQL_USER,POSTGRES_PASSWORD,POSTGRES_HOST,POSTGRES_DB,POSTGRES_USER,REDIS_HOST, REDIS_PORT, REDIS_PASSWORD
from src.gaokaollm.agent.chains.safety_chain import create_safety_classifier
from src.gaokaollm.agent.chains.intention_recognition_chain import create_intention_recognition_classifier,create_detailed_intention_recognition_classifier,create_gaokao_question_classification_classifier,create_detailed_intention_recognition_missing_score_classifier, create_detailed_intention_recognition_missing_province_classifier, create_detailed_intention_recognition_missing_electives_classifier,create_ask_for_info_classifier,create_close_question_classification_classifier,create_open_question_classification_classifier,create_score_question_classification_classifier,create_close_question_detail_classification_classifier 
from src.gaokaollm.agent.chains.instruction_chain import create_agent
from src.gaokaollm.agent.chains.sql_chain import create_sql_generator
from src.gaokaollm.agent.chains.filter_chain import create_filter_generator
from src.gaokaollm.agent.chains.rewrite_chain import create_rewrite_generator,create_aggregation_generator,create_intercept_generator
from src.gaokaollm.agent.prompt_generators import generate_retriever_prompt, generate_safety_prompt, generate_sql_prompt,generate_designed_retriever_prompt,generate_get_message_prompt,generate_designed_agent_prompt,generate_not_support_prompt,generate_wrong_message_prompt,generate_high_or_low_score_agent_prompt
from src.gaokaollm.agent.rag.mixrag.vector_database_base import VectorDatabaseBase
from src.gaokaollm.agent.rag.sqlrag.sqlManager import SqlManager
# from src.gaokaollm.utils.Logger import get_logger
from src.gaokaollm.utils.tools import extract_province_score_and_query_text,get_all_user_inputs,check_score_valid,check_elective_subjects_valid,get_province_name
from src.gaokaollm.agent.rag.mixrag.postgresManager import DatabaseManager
from src.gaokaollm.model.rerank_model import CustomReranker
from src.gaokaollm.agent.chains.university_score_chain import create_university_score_classifier
from src.gaokaollm.agent.chains.score_filter_chain import create_score_filter_generator
from src.gaokaollm.agent.chains.subject_requirement_chain import create_subject_requirement_classifier
from src.gaokaollm.agent.rag.mixrag.database_redis import RedisDatabase
from src.gaokaollm.agent.rag.mixrag.entity import EntityManager  # 新增导入

import langchain
import ast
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

redis_db = RedisDatabase()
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
    score_filter_generation: bool = True,               # 是否大学、专业等字段的提取
    subject_requirement: bool = True,                   # 是否进行选科要求检索
    rewrite: bool = True                                # 问题改写
) -> Runnable:
    
    if core_llm == None:
        core_llm = llm

    agent = create_agent(core_llm)

    safety_classifier = None
    if security:
        safety_classifier = create_safety_classifier(llm)

    intention_recognition_classifier = None
    # detailed_intention_recognition_classifier = None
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
        intention_recognition_classifier = create_intention_recognition_classifier(llm)
        detailed_intention_recognition_classifier = create_detailed_intention_recognition_classifier(llm)
        # detailed_intention_recognition_with_fields_classifier = create_detailed_intention_recognition_with_fields_classifier(llm)
        detailed_intention_recognition_missing_score_classifier = create_detailed_intention_recognition_missing_score_classifier(llm)
        detailed_intention_recognition_missing_province_classifier = create_detailed_intention_recognition_missing_province_classifier(llm)
        detailed_intention_recognition_missing_electives_classifier = create_detailed_intention_recognition_missing_electives_classifier(llm)
        gaokao_question_classification_classifier=create_gaokao_question_classification_classifier(llm)
        ask_for_info_classifier=create_ask_for_info_classifier(llm)
        close_question_classification_classifier=create_close_question_classification_classifier(llm)
        open_question_classification_classifier=create_open_question_classification_classifier(llm)
        score_question_classification_classifier=create_score_question_classification_classifier(llm)
        close_question_detail_classification_classifier=create_close_question_detail_classification_classifier(llm)
    # sql_generator = None
    # if sql_generation:
    #     sql_generator = create_sql_generator(llm)

    filter_generator = None
    if filter_generation:
        filter_generator = create_filter_generator(llm)

    university_score_classifier = None
    if university_score_classification:
        university_score_classifier = create_university_score_classifier(llm)

    score_filter_generator = None
    if score_filter_generation:
        score_filter_generator = create_score_filter_generator(llm)

    subject_requirement_classifier = None
    if subject_requirement:
        subject_requirement_classifier = create_subject_requirement_classifier(llm)

    rewrite_generator = None
    intercept_generator = None
    if rewrite:
        rewrite_generator = create_rewrite_generator(llm)
        intercept_generator = create_intercept_generator(llm)

    aggregation_generator = None
    if rewrite:
        aggregation_generator = create_aggregation_generator(llm)


    # hazard content detection
    async def security_check_node(state: agentState):
        last_message = state["messages"][-1]
        user_input = last_message.content
        print("user_input:", user_input)
        if safety_classifier is not None:
            last_message = state["messages"][-1]
            user_input = last_message.content
            safety_res = await safety_classifier.ainvoke({"user_input": user_input})
            if "危险" in safety_res:
                last_message.additional_kwargs["safety"] = "存在隐藏风险"
                return {"messages": [last_message], "user_input":user_input}
        return {"messages": [], "user_input":user_input}

    async def rewrite_node(state: agentState):
        if len(state["messages"]) > 2 and rewrite_generator is not None:    
            last_message = state["messages"][-1]
            user_input = last_message.content
            if len(state["messages"]) > 10:
                history = get_all_user_inputs(state["messages"][-10:])
            else:
                history = get_all_user_inputs(state["messages"])
            print('HHHHHHHHH')
            print(user_input)
            print(history)  
            intercept_generator_res = await intercept_generator.ainvoke({"user_input": user_input})
            print("intercept_generator_res:",intercept_generator_res)
            if intercept_generator_res =="是":
                last_message.additional_kwargs["hello"] = "社交型对话"
                return {"messages": [last_message]}
            rewrite_user_input = await rewrite_generator.ainvoke({"history":history, "user_input": user_input})
            print("rewrite_user_input:",rewrite_user_input)

            if rewrite_user_input:
                # aggregation_res = await aggregation_generator.ainvoke({"rewrites": rewrite_user_input,"user_input": user_input})
                match = re.search(r'改写结果：\s*(.*?)\s*步骤5:', rewrite_user_input)
                aggregation_res = match.group(1).strip() if match else rewrite_user_input
                print("aggregation_res",aggregation_res)
            
            last_message.content = aggregation_res
            return {"messages": [last_message], "user_input": aggregation_res}
        else:
            return {"messages": [], "user_input": state["messages"][-1].content}
    
    async def intention_recognition_node(state: agentState):
        if intention_recognition_classifier is not None:
            last_message = state["messages"][-1]
            user_input = last_message.content
            print("len(state['messages']):", len(state["messages"]))
            # 检查消息数量
            if len(state["messages"]) >= 3:
                last_3th_messages = state["messages"][-3]
                ask_for_recommendation = await open_question_classification_classifier.ainvoke({"user_input": last_3th_messages.content})
                if re.search(r'换一(?:换|批)', user_input) and ask_for_recommendation == "1":
                    last_message.additional_kwargs["retriever"] = "重新生成回复"
                    print("检测到用户输入中包含换一换或换一批请求")
                    return {"messages": [last_message]}
                last_2th_messages = state["messages"][-2]
                info_asking = await ask_for_info_classifier.ainvoke({"input": last_2th_messages.content})
                if "是" in info_asking:
                    score_given = await detailed_intention_recognition_missing_score_classifier.ainvoke({"user_input": user_input})
                    province_given = await detailed_intention_recognition_missing_province_classifier.ainvoke({"user_input": user_input})
                    electives_given = await detailed_intention_recognition_missing_electives_classifier.ainvoke({"user_input": user_input})
                    
                    if ("是" in score_given or "是" in province_given or "是" in electives_given) :         
                        await handle_missing_keys(state, last_message, user_input)
                        return {"messages": [last_message]}
    
            # 原有意图识别
            intention_res = await intention_recognition_classifier.ainvoke({"user_input": user_input})

            if "否" in intention_res:
                # 原有逻辑：不需要检索
                last_message.additional_kwargs["retriever"] = "不需要检索"
    
            elif "是" in intention_res:
                # 使用 score_filter_generator 获取用户输入中的专业和学校名
                filter_result = await score_filter_generator.ainvoke({"user_input": user_input})
                print("filter_result:", filter_result)
                major = None
                school = None
                for line in filter_result.split('\n'):
                    line = line.strip()
                    if line.startswith('专业：'):
                        major = line[3:].strip()
                        if major == "无":
                            major = None
                    elif line.startswith('大学：'):
                        school = line[3:].strip()
                        if school == "无":
                            school = None          
                print("major:", major)
                print("school:", school)
                # 引入 EntityManager 进行查找
                major_exists = entity_manager.major_exists(major) if major else False
                school_exists = entity_manager.school_exists(school) if school else False
                print("major_exists:", major_exists)
                print("school_exists:", school_exists)
                if major_exists or school_exists:
                    if major_exists and not school_exists :
                        create_close_question_detail_classification_classifier_res = await close_question_detail_classification_classifier.ainvoke({"user_input": user_input})
                        print("create_close_question_detail_classification_classifier_res:", create_close_question_detail_classification_classifier_res)
                        if create_close_question_detail_classification_classifier_res == "1":
                            await handle_missing_keys(state, last_message, user_input)  
                            return {"messages": [last_message]}     
                        elif create_close_question_detail_classification_classifier_res == "2":
                            pass
                    else:
                        pass
                    close_question_classification_classifier_res = await close_question_classification_classifier.ainvoke({"user_input": user_input})
                    print("close_question_classification_classifier_res:", close_question_classification_classifier_res)
                    if close_question_classification_classifier_res == "1":
                        # 选科要求
                        last_message.additional_kwargs["retriever"] = "需要选科要求检索"
                        print("选科要求检索")
                        
                    elif close_question_classification_classifier_res == "2":
                        score_intention = await score_question_classification_classifier.ainvoke({"user_input": user_input})
                        print("score_intention:", score_intention)
                        if score_intention == "1":
                            last_message.additional_kwargs["retriever"] = "需要分数线检索"
                            print("分数线检索")
                        elif score_intention == "2":
                            last_message.additional_kwargs["retriever"] = "不支持的功能"
                            last_message.additional_kwargs["not_support_function"] = "不支持的功能：最高分、平均分、最高位次、平均位次等"
                            print("不支持的功能")
                    elif close_question_classification_classifier_res == "3":
                        last_message.additional_kwargs["retriever"] = "需要普通检索"
                        print("需要普通检索")
                    else:
                        pass
                else:
                    open_question_classification_classifier_res = await open_question_classification_classifier.ainvoke({"user_input": user_input})
                    print("open_question_classification_classifier_res:", open_question_classification_classifier_res)
                    if open_question_classification_classifier_res == "1":
                        await handle_missing_keys(state, last_message, user_input)         
                    elif open_question_classification_classifier_res == "2":
                        last_message.additional_kwargs["retriever"] = "不需要检索"
            return {"messages": [last_message]}             
        return {"messages": []}
    
    async def handle_missing_keys(state: agentState, last_message, user_input):
        private_info = state["private_info"]
        print("private_info:", private_info)
        redis_info = redis_db.get_key(private_info)
        print("redis_info:", redis_info)
        required_keys = ["score", "province_id", "elective_subjects"]
        missing_keys = [key for key in required_keys if not redis_info.get(key)]
        print("missing_keys:", missing_keys)
        info_msgs = ""

         # 检查省份字段
        cls_res = await detailed_intention_recognition_missing_province_classifier.ainvoke({"user_input": user_input})
        if "是" in cls_res:
            filter_result = await filter_generator.ainvoke({"user_input": user_input})
            try:
                _, province, _, _ = extract_province_score_and_query_text(filter_result)
            except Exception:
                province = ""
            redis_db.update_key(private_info, {"province_id": province})
            info_msgs += ("" if province else ";省份信息提取失败")
        elif "否" in cls_res and "province_id" in missing_keys:
            info_msgs += ";缺少省份信息"
        
        # 检查分数字段
        cls_res = await detailed_intention_recognition_missing_score_classifier.ainvoke({"user_input": user_input})
        if "是" in cls_res:
            print("call filter_generator for score")
            filter_result = await filter_generator.ainvoke({"user_input": user_input})
            print("filter_result:", filter_result)
            try:
                score, _, _, _ = extract_province_score_and_query_text(filter_result)
            except Exception:
                score = ""
            # 将分数字段转换为 int，如转换失败则视为非法
            try:
                score_int = int(score)
            except Exception:
                score_int = None
            # 从 Redis 获取省份编号；如果不存在，则传 0 采用最宽松规则
            province_str = redis_db.get_key(private_info).get("province_id", 0)
            try:
                province_int = int(province_str)
            except Exception:
                province_int = 0
            if score_int is None or not check_score_valid(score_int, province_int):
                info_msgs += ";分数信息非法"
            else:
                redis_db.update_key(private_info, {"score": score})
                print("score:", score)
        elif "否" in cls_res and "score" in missing_keys:
            info_msgs += ";缺少分数信息"
          
        # 检查选考信息字段
        cls_res = await detailed_intention_recognition_missing_electives_classifier.ainvoke({"user_input": user_input})
        if "是" in cls_res:
            filter_result = await filter_generator.ainvoke({"user_input": user_input})
            try:
                _, _, subjects, _ = extract_province_score_and_query_text(filter_result)
            except Exception:
                subjects = ""
            # 如果选考信息提取结果为字符串，则尝试转换为列表（以逗号分隔）
            if isinstance(subjects, str):
                subjects_list = [s.strip() for s in subjects.split(",") if s.strip()]
            else:
                subjects_list = subjects
            # 从 Redis 中获取省份编号，若没有则传 0
            province_str = redis_db.get_key(private_info).get("province_id", 0)
            try:
                province_int = int(province_str)
            except Exception:
                province_int = 0
            if not check_elective_subjects_valid(subjects_list, province_int):
                info_msgs += ";选考信息非法"
            elif subjects_list != ""and subjects_list:
                redis_db.update_key(private_info, {"elective_subjects": subjects})
                print("subjects:", subjects)
            else:
                pass
        elif "否" in cls_res and "elective_subjects" in missing_keys:
            info_msgs += ";缺少选考信息"
        
        if info_msgs:
            print("info_msgs:", info_msgs)
            last_message.additional_kwargs["info"] = info_msgs
        
        # 从 Redis 中获取更新后的 missing_keys，并根据结果选择检索类型...
        redis_info = redis_db.get_key(private_info)
        missing_keys = [key for key in required_keys if not redis_info.get(key)]
        print("missing_keys after update:", missing_keys)
        print("redis_info after update:", redis_info)
        if not missing_keys:
            last_message.additional_kwargs["retriever"] = "需要专门检索"
            print("需要专门检索")
        else:
            last_message.additional_kwargs["retriever"] = "不需要检索"
            print("不需要检索")

    # similarity retriever
    async def retriever_node(state: agentState):
        if main_database is not None:
            last_message = state["messages"][-1]
            user_input = last_message.content

            retriever_result_list, _ = main_database.search(user_input)
            
            system_message_list = [SystemMessage(content=generate_retriever_prompt())] 
            for r in retriever_result_list:
                system_message_list.append(SystemMessage(content=r))            
            return {"messages":system_message_list}
        
        return {"messages": []}

    async def designed_retriever_node(state: agentState):
        print('designed retriever using redis keywords')
        db_manager = DatabaseManager()
        
        private_info = state["private_info"]
        # 从 redis 中读取存储的其它关键词数据
        redis_info = redis_db.get_key(private_info)
        score_str = redis_info.get("score", "")
        province_str = redis_info.get("province_id", "")
        
        score = int(score_str) if score_str and score_str.isdigit() else None
        province = int(province_str) if province_str and province_str.isdigit() else None
        subjects_str = redis_info.get("elective_subjects", "")
        if not subjects_str:
            subjects = []
        elif subjects_str.strip().startswith('[') and subjects_str.strip().endswith(']'):
            try:
                subjects = ast.literal_eval(subjects_str)
            except Exception as e:
                raise ValueError("Invalid elective_subjects format (list expected): " + str(e))
            if not (isinstance(subjects, list) and all(isinstance(s, str) for s in subjects)):
                raise ValueError("Evaluated elective_subjects is not a list of strings")
        elif ',' in subjects_str:
            subjects = [s.strip() for s in subjects_str.split(',')]
            if not subjects or any(s == "" for s in subjects):
                raise ValueError("Invalid elective_subjects format (empty subject found)")
        else:
            raise ValueError("Unexpected elective_subjects format")
        print("从 redis 获取到关键词：score=%s, province=%s, subjects=%s" % (score, province, subjects))
        
        if state["messages"][-1].additional_kwargs.get("retriever") == "重新生成回复":
            query_text_list = []
        else:
            # 获取用户本次会话的所有输入
            all_user_inputs = get_all_user_inputs(state["messages"])
            # 调用 filter_generator 获取过滤结果，并解析出 query_text_list
            filter_result = await filter_generator.ainvoke({"user_input": all_user_inputs})
            print("filter_result:", filter_result)
            try:
                _tmp_score, _tmp_province, _tmp_subjects, query_text_list = extract_province_score_and_query_text(filter_result)
            except ValueError:
                print("filter_result 格式不正确，重新调用 filter_generator")
                filter_result = await filter_generator.ainvoke({"user_input": all_user_inputs})
                _tmp_score, _tmp_province, _tmp_subjects, query_text_list = extract_province_score_and_query_text(filter_result)
            print("从 filter_generator 获取到 query_text_list: %s" % query_text_list)
        
        # year 字段保持固定，其余从 Redis 和 filter_generator 获取
        year = 2024
        # 首先调用 search_with_filters
        retriever_dict = db_manager.search_with_filters(year, province, score, query_text_list, subjects, top_k=30)
        print("search_with_filters result:", retriever_dict)
        
        # 检查 search_with_filters 返回的分层结果是否均为空（使用分层 keys："可冲击", "较稳妥", "可保底"）
        if (isinstance(retriever_dict, dict)
            and any(len(retriever_dict.get(seg, [])) == 0 for seg in ["可冲击", "较稳妥", "可保底"])):
            print("分层搜索结果为空，调用 search_without_segmentation")
            # 调用新实现的 search_without_segmentation，不进行分层
            overall_results = db_manager.search_without_segmentation(year, province, score, query_text_list, subjects, top_k=30)
            # 保留9个结果，调用 rerank 排序（以列表形式调用）
            if query_text_list is None or len(query_text_list) == 0:
                query_text = "大学"
            else:
                query_text = " ".join([text for text, _ in query_text_list])
            reranker = CustomReranker()
            rerank_results = reranker.rerank(query_text, overall_results, top_k=9)
            final_results = [r for r, _ in rerank_results]
            db_manager.close()
            last_message = state["messages"][-1]
            last_message.additional_kwargs["retriever"] = "高分/低分定制"
            # 每个志愿开头加上 "第i志愿: "，并返回
            for i, r in enumerate(final_results):
                final_results[i] = f"第{i+1}志愿: {r}"
            return {
                "messages": [
                    SystemMessage(content="\n".join(final_results))
                ]
            }
        
        # 原有逻辑处理分层数据
        if query_text_list is None or len(query_text_list) == 0:
            query_text = "大学"
        else:
            query_text = " ".join([text for text, _ in query_text_list])
        reranker = CustomReranker()
        rerank_dict = {}
        for seg in ["可冲击", "较稳妥", "可保底"]:
            items = retriever_dict.get(seg, [])
            results = reranker.rerank(query_text, items, top_k=3)
            rerank_dict[seg] = results
        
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

    # # sql retriever
    # async def sql_retriever_node(state: agentState):
    #     if sql_generator is not None:
    #         last_message = state["messages"][-1]
    #         user_input = last_message.content
    
    #         sql_query = await sql_generator.ainvoke({"user_input": user_input})
    #         sql_query = SqlManager.extract_sql_code(sql_query)
    #         SqlManager.save_user_query_data(user_input, sql_query)
    #         result = None
    #         try:
    #             query_result = SqlManager.execute_sql_query_to_str(
    #                 host=MYSQL_HOST,
    #                 port=MYSQL_PORT,
    #                 user=MYSQL_USER,
    #                 password=MYSQL_PASSWORD,
    #                 database=MYSQL_DB,
    #                 query=sql_query
    #             )
    #             result = SqlManager.execute_pd_to_list(query_result)
    #         except Exception as e:
    #             logger.warning(f"sql查询失败---{sql_query}---{e}")
            
    #         if result is not None:
    #             system_message_list = [SystemMessage(content=generate_sql_prompt(user_input))]
    #             for r in result[:20]:
    #                 system_message_list.append(SystemMessage(content=r))
    #             return {"messages": system_message_list}
    #         else:
    #             return {"messages":[]}

    #     return {"messages": []}

    # 查询大学分数线信息
    async def university_score_retriever_node(state: agentState):
        print('university score retriever')
        return await university_score_subject_requirement_criteria_func(state, "university_score")    

    async def subject_requirement_retriever_node(state: agentState):
        print('subject requirement retriever')
        return await university_score_subject_requirement_criteria_func(state, "subject_requirement")
    

    async def university_score_subject_requirement_criteria_func(state: agentState, type: str):
        db_manager = DatabaseManager()
        
        # all_user_inputs = get_all_user_inputs(state["messages"])
        user_input = state["messages"][-1].content
        filter_result = await score_filter_generator.ainvoke({"user_input": user_input})

        # 解析过滤器结果
        university = None
        major = None
        year = None
        province = None
        other_info = ""
        
        for line in filter_result.split('\n'):
            line = line.strip()
            if line.startswith('大学：'):
                university = line[3:].strip()
            elif line.startswith('专业：'):
                major = line[3:].strip()
            elif line.startswith('年份：'):
                year = line[3:].strip()
            elif line.startswith('省份：'):
                province = line[3:].strip().replace("省","").replace("市","")
            elif line.startswith('其他信息：'):
                other_info = line[5:].strip()
        print("以下是选科/分数线查询条件：")
        print("university:", university)
        print("major:", major)
        print("year:", year)
        print("province:", province)
        print("other_info:", other_info)

        score_results = None
        if university:
            if type == 'university_score':
                score_results = db_manager.search_university_scores(
                    year=year,
                    university=university,
                    major=major,
                    province=province,
                    other_info=other_info,
                    top_k=10
                )
                print("score_results:", score_results)
                system_message_list = [SystemMessage(content=f"为您查询到{university}，{year}年，{major}专业的分数线信息：")] 
            elif type == 'subject_requirement':
                score_results = db_manager.search_subject_requirement(
                    year=year,
                    university=university,
                    major=major,
                    province=province,
                    other_info=other_info,
                    top_k=10
                )
                print("score_results:", score_results)
                system_message_list = [SystemMessage(content=f"为您查询到{university}，{year}年，{major}专业的选科要求信息：")]

            if score_results:
                for result in score_results:
                    system_message_list.append(SystemMessage(content=str(result)))
            else:
                system_message_list.append(SystemMessage(content="未找到相关分数线信息。"))
                
            db_manager.close()
            return {"messages": system_message_list}
            
        return {"messages": []}


    # LLM response
    async def agent_node(state: agentState):
        messages = state["messages"][:]
        last_message = state["messages"][-1]

        # hint message will disappear in the next round of conversation
        if (isinstance(last_message, HumanMessage)
            and last_message.additional_kwargs.get("safety") is not None):
            print("----safty problem----\n")
            hint_message = SystemMessage(
                content=generate_safety_prompt()
            )
            messages.append(hint_message)

        if (isinstance(last_message, HumanMessage)
            and last_message.additional_kwargs.get("not_support_function") is not None):
            hint_message = SystemMessage(
                content="当前情况是" + last_message.additional_kwargs.get("not_support_function") + generate_not_support_prompt()
            )
            messages.append(hint_message)

        if isinstance(last_message, HumanMessage) and last_message.additional_kwargs.get("info") is not None:
            info = last_message.additional_kwargs.get("info")
            if "非法" in info:
                print("----非法输入----\n", info)
                private_info = state["private_info"]
                redis_info =redis_db.get_key(private_info)
                province_str = redis_info.get("province_id", "")
                if not province_str:
                    province_str = "未知"
                else:
                    province_str = get_province_name(int(province_str))
                hint_message = SystemMessage(
                content="检测到非法输入，请根据非法信息提示和用户省份提示用户检查信息"+"当前用户省份为"+province_str+"，非法信息包括"+info+generate_wrong_message_prompt()
                )
            else:
                print("----缺少信息----\n", info)
                hint_message = SystemMessage(
                content="当前缺少的信息有" + info + generate_get_message_prompt()
                )
            messages.append(hint_message)

        # hint message will disappear in the next round of conversation
        if(isinstance(last_message, SystemMessage)):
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
            else:
                pass
            messages.append(HumanMessage(content=state["user_input"]))    
        else:
            pass
        # trunction
        # 根据不同情形选择不同的截断配置
        print("messages before truncation:", messages)
        trunc_config = llm_truncation_config
        last_message = messages[-1] if messages else None
        if last_message:
            if isinstance(last_message, HumanMessage) and last_message.additional_kwargs.get("hello") is not None:
                print("社交型对话：保留用户输入")
                trunc_config = TruncationConfig(
                    token_counter=len,
                    max_tokens=1,
                    strategy="last",
                    allow_partial=False
                )
            elif isinstance(last_message, SystemMessage) and (
                messages[-2].additional_kwargs.get("safety") is not None or
                messages[-2].additional_kwargs.get("not_support_function") is not None or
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
            elif len(messages) >= 3 and isinstance(messages[-3], SystemMessage) and (messages[-4].additional_kwargs.get("retriever") == "需要专门检索" or messages[-4].additional_kwargs.get("retriever") == "高分/低分定制"):
                # 定制化回答情形：保留系统消息、 以及最后一次用户输入
                print("定制化回答情形：保留系统消息、 以及最后一次用户输入")
                trunc_config = TruncationConfig(
                    token_counter=len,
                    max_tokens=3,
                    strategy="last",
                    allow_partial=False
                )
            else:
                pass
        else:
            pass
        
        if trunc_config:
            windowed_messages = trim_messages(messages, **asdict(trunc_config))
        else:
            windowed_messages = messages

        print("windowed_messages:", windowed_messages)

        agent_output = await agent.ainvoke(
            {
                "user_input": windowed_messages
            }
        )
        return {"messages":[
            AIMessage(
                content=agent_output
            )
        ]}


    def security_selector(state: agentState) -> Literal["rewrite_node", "agent_node"]:
        last_message = state["messages"][-1]
        if last_message.additional_kwargs.get("safety"):
            return "agent_node"
        return "rewrite_node"
    
    def rewrite_selector(state: agentState) -> Literal["intention_recognition_node", "agent_node"]:
        last_message = state["messages"][-1]
        if last_message.additional_kwargs.get("hello"):
            return "agent_node"
        return "intention_recognition_node"
    
    def intention_recognition_selector(state: agentState):
        last_message = state["messages"][-1]
        retriever_type = last_message.additional_kwargs.get("retriever")
        print(retriever_type)
        if retriever_type == "不需要检索":
            return "agent_node"
        elif retriever_type ==  "需要普通检索":
            return ["retriever_node"]
        elif retriever_type ==  "需要专门检索":
            return ["designed_retriever_node"]
        elif retriever_type == "需要分数线检索":
            return ["university_score_retriever_node"]
        elif retriever_type == "不支持的功能":
            return ["agent_node"]
        elif retriever_type == "需要选科要求检索":
            return ["subject_requirement_retriever_node"]
        elif retriever_type == "重新生成回复":
            return ["designed_retriever_node"]
        else:
            # 如果没有匹配的类型，返回默认节点
            return "agent_node"

    workflow = StateGraph(agentState)
    
    workflow.add_node(security_check_node)
    workflow.add_node(rewrite_node)
    workflow.add_node(intention_recognition_node)
    workflow.add_node(retriever_node)
    # workflow.add_node(sql_retriever_node)
    workflow.add_node(designed_retriever_node)
    workflow.add_node(university_score_retriever_node)
    workflow.add_node(subject_requirement_retriever_node)
    workflow.add_node(agent_node)

    workflow.add_edge(START, "security_check_node")
    workflow.add_conditional_edges("security_check_node", security_selector)
    workflow.add_conditional_edges("rewrite_node", rewrite_selector)
    workflow.add_conditional_edges("intention_recognition_node", intention_recognition_selector)

    workflow.add_edge(["retriever_node"], "agent_node")
    workflow.add_edge(["designed_retriever_node"], "agent_node")
    workflow.add_edge("university_score_retriever_node", "agent_node")
    workflow.add_edge("subject_requirement_retriever_node", "agent_node")
    workflow.add_edge("agent_node", END)
    
    return workflow.compile(checkpointer=checkpointer)