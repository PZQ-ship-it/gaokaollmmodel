from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable

score_filter_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是一个专业的高考志愿填报分析专家，需要从用户输入中提取查询大学分数线所需的关键信息。**必须用中文回答！**

            ## 提取规则：
            1. 提取用户想查询的大学名称
            2. 提取用户想查询的专业名称（如果没有则输出 无信息 ）
            3. 提取用户想查询的年份，只提取数字（如果没有默认输出 无信息 ）
            4. 提取用户提供的其他个人信息（如省份、分数等）和偏好信息
            
            ## 输出格式：
            大学：xxx
            专业：xxx（如果没有默认输出 无信息 ）
            年份：xxx（如果没有默认输出 无信息 ）
            其他信息：xxx（用简要的话总结用户的个人信息和偏好）
            """
        ),
        (
            "user",
            """## 当前用户输入：
            {user_input}

            ## 你的任务：
            按照指定格式提取并输出信息。"""
        )
    ]
)

def create_score_filter_generator(llm: BaseLanguageModel) -> Runnable:
    """return the score filter generator chain runnable."""
    return score_filter_template | llm | StrOutputParser() 