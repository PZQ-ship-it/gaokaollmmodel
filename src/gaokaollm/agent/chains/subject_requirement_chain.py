from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import BaseTransformOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable
from src.gaokaollm.utils.tools import clean
subject_requirement_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是一个专业的高考志愿填报分析专家，需要判断用户的问题是否关于选科要求的问题。**必须用中文回答！**

            ## 判断规则：
            1. 如果用户询问某大学或某专业的选科要求，回答"是"
            2. 其他问题回答"否"
            """
        ),
        (
            "user",
            """## 当前用户输入：
            {user_input}

            ## 你的任务：
            判断用户问题是否是关于查询选科要求的问题，只需回答"是"或"否"。不用解释原因。"""
        )
    ]
)

def create_subject_requirement_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the university score classifier chain runnable."""
    return subject_requirement_template | llm | StrOutputParser() | clean