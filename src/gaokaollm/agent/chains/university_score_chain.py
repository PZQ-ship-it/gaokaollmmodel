from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import BaseTransformOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable
from src.gaokaollm.utils.tools import clean
university_score_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是一个专业的高考志愿填报分析专家，需要判断用户的问题是否是关于查询某大学分数线、位次、最低分、最低位次的问题。**必须用中文回答！**

            ## 判断规则：
            1. 如果用户询问某大学的分数线信息，回答"是"
            2. 如果用户询问某大学的录取最低分信息，回答"是"
            3. 如果用户询问某大学的位次信息，回答"是"
            4. 如果用户询问某大学的录取最低位次信息，回答"是"
            5. 如果用户询问某大学的录取平均分、最高分等其他分数信息，回答"不支持"
            6. 如果用户询问某大学的录取最高位次、平均位次等其他位次信息，回答"不支持"
            7. 其他问题回答"否"
            """
        ),
        (
            "user",
            """## 当前用户输入：
            {user_input}

            ## 你的任务：
            判断用户问题是否是关于查询大学分数线和位次的问题，只需回答"是"、"不支持"或"否"。不用解释原因。"""
        )
    ]
)

def create_university_score_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the university score classifier chain runnable."""
    return university_score_template | llm | StrOutputParser() | clean