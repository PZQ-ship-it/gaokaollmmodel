from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable
from src.gaokaollm.utils.tools import clean
score_filter_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是一个专业的高考志愿填报分析专家，需要从**用户输入**中提取关键信息,包括大学名称、专业名称，用户问题中的年份、用户所在的省份和其他信息。如果大学名称是缩写，请根据你的知识将其改写为完整的名称。输入请严格遵守**输出格式**！**必须用中文回答！**

            ## 提取规则：
            1. 在大学字段中，提取用户想查询的大学名称，如果大学名称是缩写，请根据你的知识将其恢复为完整的名称
            2. 在专业字段中，提取用户想查询的专业名称，专业名称不需要补全，模糊一点即可，如果没有则输**无**
            3. 在年份字段中，提取用户想查询的年份，只提取数字，如果没有输出**无**
            4. 在省份字段中，提取用户所在的省份或市区,如果省份或市区是简称，请根据你的知识将其恢复为全名。如果没有输出**无**。
            5. 在其他信息字段中，用简要的话总结用户的个人信息和偏好
            
            ## 注意：
            千万不要将大学名称和用户所在的省份或市区混肴！！！
            如果用户没有提到其所在的省份或市区，省份字段输出**无**。如果用户没有提到大学名称，大学字段输出**无**。如果用户没有提到专业名称，专业字段输出**无**。如果用户没有提到年份，年份字段输出**无**。如果用户没有提到其他信息，其他信息字段输出**无**。

            ## 输出格式：
            大学：xxx
            专业：xxx
            年份：xxx
            省份：xxx
            其他信息：xxx
            """
        ),
        (
            "user",
            """## 用户输入：
            {user_input}

            ## 你的任务：
            按照指定格式提取并输出信息。"""
        )
    ]
)

def create_score_filter_generator(llm: BaseLanguageModel) -> Runnable:
    """return the score filter generator chain runnable."""
    return score_filter_template | llm | StrOutputParser() | clean