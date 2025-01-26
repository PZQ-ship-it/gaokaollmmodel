from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import BaseTransformOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable
    
# intent detection
intention_recognition_template = ChatPromptTemplate.from_messages(
    [
        ( 
            "system", """你是一个擅长分析文本内容的专家,能够敏锐地识别出一段文字是否与高考相关。**务必用中文回答！**"""
        ),
        (
            "user", """## 任务描述：
            你将帮助检测用户输入是否与**高考**相关。与**高考**相关的问题类型包括：
            1. 院校信息:包括院校代码、学校名称、学科门类、专业名称、招生计划、学制、年学费、选科要求、录取批次、隶属关系、办学层次、办学类型、学校性质以及是否属于“双一流”高校等信息。
            2. 院校分数线:专业名称、最低录取分数、最低位次、选科要求、录取批次等相关信息。

            如果用户输入与高考相关，输出**是**;如果内容与高考不相关，则输出**否**。不用输出其他内容。

            ## 用户输入:
            {user_input}"""
        )
    ]
)
def create_intention_recognition_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the guard chain runnable."""
    return intention_recognition_template | llm | StrOutputParser()

# intent detection for detailed topics
detailed_intention_recognition_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", """你是一个擅长分析文本内容的专家,能够敏锐地识别出一段文字是否与高考选学校专业填志愿相关。**务必用中文回答！**"""
        ),
        (
            "user", """## 任务描述：
            你将帮助检测用户输入是否与**高考选专业填志愿**相关。与**高考选学校专业填志愿**相关的问题类型包括：
            1. 用户提供了具体的高考分数和录取省份，并希望根据这些信息推荐适合的院校和专业。

            如果用户输入满足“提供了具体的高考分数和录取省份”，输出**是**;如果没有，则输出**否**。不用输出其他内容。

            ## 用户输入:
            {user_input}"""
        )
    ]
)

def create_detailed_intention_recognition_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the detailed intention recognition chain runnable."""
    return detailed_intention_recognition_template | llm | StrOutputParser()