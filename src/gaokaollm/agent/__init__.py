from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import date  # noqa: TCH003
from typing import TYPE_CHECKING, Callable, Literal
from uuid import uuid4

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
from src.gaokaollm.agent.config.settings import MYSQL_DB, MYSQL_HOST, MYSQL_PASSWORD, MYSQL_PORT, MYSQL_USER
from src.gaokaollm.agent.chains.safety_chain import create_safety_classifier
from src.gaokaollm.agent.chains.intention_recognition_chain import create_intention_recognition_classifier,create_detailed_intention_recognition_classifier
from src.gaokaollm.agent.chains.instruction_chain import create_agent
from src.gaokaollm.agent.chains.sql_chain import create_sql_generator
from src.gaokaollm.agent.prompt_generators import generate_retriever_prompt, generate_safety_prompt, generate_sql_prompt,generate_designed_retriever_prompt
from src.gaokaollm.agent.rag.mixrag.vector_database_base import VectorDatabaseBase
from src.gaokaollm.agent.rag.sqlrag.sqlManager import SqlManager
from src.gaokaollm.utils.Logger import logger

import langchain
langchain.verbose = False
langchain.debug = False
langchain.llm_cache = False

class agentState(TypedDict):
    # Messages have the type "list". The `add_messages` function
    # in the annotation defines how this state key should be updated
    # (in this case, it appends messages to the list, rather than overwriting them)
    messages: Annotated[list, add_messages]     # message list
    user_input: str                             # user question


def create_gaokao_agent(
    llm: BaseLanguageModel,
    main_database: VectorDatabaseBase = None,
    llm_truncation_config: TruncationConfig = None,
    checkpointer: BaseCheckpointSaver = None,
    security: bool = True,
    intention_recognition: bool = True,
    sql_generation: bool = True,
) -> Runnable:
    
    agent = create_agent(llm)

    safety_classifier = None
    if security:
        safety_classifier = create_safety_classifier(llm)

    intention_recognition_classifier = None
    if intention_recognition:
        intention_recognition_classifier = create_intention_recognition_classifier(llm)
        detailed_intention_recognition_classifier = create_detailed_intention_recognition_classifier(llm)

    sql_generator = None
    if sql_generation:
        sql_generator = create_sql_generator(llm)

    # hazard content detection
    async def security_check_node(state: agentState):
        last_message = state["messages"][-1]
        user_input = last_message.content
        if safety_classifier is not None:
            last_message = state["messages"][-1]
            user_input = last_message.content
            safety_res = await safety_classifier.ainvoke({"user_input": user_input})
            if "危险" in safety_res:
                last_message.additional_kwargs["safety"] = "存在隐藏风险"
                return {"messages": [last_message], "user_input":user_input}
        return {"messages": [], "user_input":user_input}

    # intention_recognition
    async def intention_recognition_node(state: agentState):
        if intention_recognition_classifier is not None:
            last_message = state["messages"][-1]
            user_input = last_message.content
            intention_res = await intention_recognition_classifier.ainvoke({"user_input": user_input})
            if "否" in intention_res:
                last_message.additional_kwargs["retriever"] = "不需要检索"
            elif "是" in intention_res:
                # 进一步识别是否是高考选学校专业填志愿相关的话题
                detailed_intention_res = await detailed_intention_recognition_classifier.ainvoke({"user_input": user_input})
                print(detailed_intention_res)
                if "是" in detailed_intention_res:
                    last_message.additional_kwargs["retriever"] = "需要专门检索"
                else:
                    last_message.additional_kwargs["retriever"] = "需要普通检索"
            return {"messages": [last_message]}
        return {"messages": []}
    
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

    # designed retriever for specific topics
    async def designed_retriever_node(state: agentState):
        if main_database is not None:
            print('designed retriever')
            last_message = state["messages"][-1]
            user_input = last_message.content

            retriever_result_list, _ = main_database.search(user_input)
            
            system_message_list = [generate_designed_retriever_prompt()] 
            for r in retriever_result_list:
                system_message_list.append(SystemMessage(content=r))            
            return {"messages":system_message_list}
        
        return {"messages": []}

    # sql retriever
    async def sql_retriever_node(state: agentState):
        if sql_generator is not None:
            last_message = state["messages"][-1]
            user_input = last_message.content
    
            sql_query = await sql_generator.ainvoke({"user_input": user_input})
            sql_query = SqlManager.extract_sql_code(sql_query)
            SqlManager.save_user_query_data(user_input, sql_query)
            result = None
            try:
                query_result = SqlManager.execute_sql_query_to_str(
                    host=MYSQL_HOST,
                    port=MYSQL_PORT,
                    user=MYSQL_USER,
                    password=MYSQL_PASSWORD,
                    database=MYSQL_DB,
                    query=sql_query
                )
                result = SqlManager.execute_pd_to_list(query_result)
            except Exception as e:
                logger.warning(f"sql查询失败---{sql_query}---{e}")
            
            if result is not None:
                system_message_list = [SystemMessage(content=generate_sql_prompt(user_input))]
                for r in result[:20]:
                    system_message_list.append(SystemMessage(content=r))
                return {"messages": system_message_list}
            else:
                return {"messages":[]}

        return {"messages": []}

    # LLM response
    async def agent_node(state: agentState):
        messages = state["messages"][:]
        last_message = state["messages"][-1]

        # hint message will disappear in the next round of conversation
        if (isinstance(last_message, HumanMessage)
            and last_message.additional_kwargs.get("safety") is not None):
            hint_message = SystemMessage(
                content=generate_safety_prompt()
            )
            messages.append(hint_message)

        messages.append(HumanMessage(content=state["user_input"]))
        
        # trunction
        windowed_messages = (
            trim_messages(messages, **asdict(llm_truncation_config))
            if isinstance(llm_truncation_config, TruncationConfig)
            else messages
        )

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


    def security_selector(state: agentState) -> Literal["intention_recognition_node", "agent_node"]:
        last_message = state["messages"][-1]
        if last_message.additional_kwargs.get("safety"):
            return "agent_node"
        return "intention_recognition_node"
    
    def intention_recognition_selector(state: agentState):
        last_message = state["messages"][-1]
        retriever_type = last_message.additional_kwargs.get("retriever")
        print(retriever_type)
        if retriever_type == "不需要检索":
            return "agent_node"
        return ["retriever_node", "sql_retriever_node"]

    workflow = StateGraph(agentState)
    
    workflow.add_node(security_check_node)
    workflow.add_node(intention_recognition_node)
    workflow.add_node(retriever_node)
    workflow.add_node(sql_retriever_node)
    workflow.add_node(agent_node)

    workflow.add_edge(START, "security_check_node")
    workflow.add_conditional_edges("security_check_node", security_selector)
    workflow.add_conditional_edges("intention_recognition_node", intention_recognition_selector)
    workflow.add_edge(["retriever_node","sql_retriever_node"], "agent_node")
    workflow.add_edge("agent_node", END)
    
    return workflow.compile(checkpointer=checkpointer)