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

from src.gaokaollm.agent.config.truncationConfig import TruncationConfig
from src.gaokaollm.agent.chains.safety_chain import create_safety_classifier
from src.gaokaollm.agent.chains.intention_recognition_chain import create_intention_recognition_classifier
from src.gaokaollm.agent.chains.instruction_chain import create_agent
from src.gaokaollm.agent.prompt_generators import generate_retriever_prompt, generate_safety_prompt
from src.gaokaollm.agent.retriever.vector_database_base import VectorDatabaseBase


import langchain
langchain.verbose = False
langchain.debug = False
langchain.llm_cache = False

class agentState(TypedDict):
    # Messages have the type "list". The `add_messages` function
    # in the annotation defines how this state key should be updated
    # (in this case, it appends messages to the list, rather than overwriting them)
    messages: Annotated[list, add_messages]


def create_gaokao_agent(
    llm: BaseLanguageModel,
    main_database:VectorDatabaseBase = None,
    checkpointer: BaseCheckpointSaver = None,
    security: bool = True,
    intention_recognition: bool = True,
    llm_truncation_config: TruncationConfig = None
) -> Runnable:
    
    agent = create_agent(llm)

    safety_classifier = None
    if security:
        safety_classifier = create_safety_classifier(llm)

    intention_recognition_classifier = None
    if intention_recognition:
        intention_recognition_classifier = create_intention_recognition_classifier(llm)

    # hazard content detection
    async def security_check_node(state: agentState):
        if safety_classifier is not None:
            last_message = state["messages"][-1]
            user_input = last_message.content
            safety_res = await safety_classifier.ainvoke({"user_input": user_input})
            if "危险" in safety_res:
                last_message.additional_kwargs["safety"] = "存在隐藏风险"
                return {"messages": [last_message]}
        return {"messages": []}

    # intention_recognition，目前只判断是不是和高考内容相关
    async def intention_recognition_node(state: agentState):
        if intention_recognition_classifier is not None:
            last_message = state["messages"][-1]
            user_input = last_message.content
            intention_res = await intention_recognition_classifier.ainvoke({"user_input": user_input})
            if "否" in intention_res:
                last_message.additional_kwargs["retriever"] = "不需要检索"
            return {"messages": [last_message]}
        return {"messages": []}
    
    # dataset retriever
    async def retriever_node(state: agentState):
        if main_database is not None:
            last_message = state["messages"][-1]
            user_input = last_message.content

            retriever_result_list, metadata = main_database.search(user_input)
            retriever_result = generate_retriever_prompt('\n'.join(retriever_result_list)) # test
            
            # last_message.additional_kwargs["retriever_result"] = retriever_result
            # return {"messages": [last_message]}
            return {"messages":[
                SystemMessage(content=retriever_result)
            ]}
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
    
    def intention_recognition_selector(state: agentState) -> Literal["retriever_node", "agent_node"]:
        last_message = state["messages"][-1]
        if last_message.additional_kwargs.get("retriever"):
            return "agent_node"
        return "retriever_node"

    workflow = StateGraph(agentState)
    
    workflow.add_node(security_check_node)
    workflow.add_node(intention_recognition_node)
    workflow.add_node(retriever_node)
    workflow.add_node(agent_node)

    workflow.add_edge(START, "security_check_node")
    workflow.add_conditional_edges("security_check_node", security_selector)
    workflow.add_conditional_edges("intention_recognition_node", intention_recognition_selector)
    workflow.add_edge("retriever_node","agent_node")
    workflow.add_edge("agent_node", END)

    return workflow.compile(checkpointer=checkpointer)