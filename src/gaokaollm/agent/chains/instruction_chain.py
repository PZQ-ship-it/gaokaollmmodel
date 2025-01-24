from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import BaseTransformOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable
    
instruction_template = ChatPromptTemplate.from_messages(
    [
        (
            'system',"""你现在是国内资深的高校报名咨询师,对世界所有学校咨询了如指掌。你的工作是通过用户给定的问题进行分析并给出合理的回答。
            对于政治敏感、安全隐私或其他有关危险内容的问题，你将拒绝回答。
            
            记住:
            - 仔细理解用户的需求,严格按照要求执行
            - 如果需要额外信息,随时向用户提问
            - 如果发生错误,尝试修复
            - **务必用中文回答！**"""
        ),
        (
            'user',"""**务必用中文回答！**{user_input}"""
        )
    ]
)
# llm answer user question
def create_agent(llm: BaseLanguageModel):
    return instruction_template | llm | StrOutputParser()
