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
            3. 志愿填报：与志愿填报相关的各类问题。

            如果用户输入与高考相关，输出**是**;如果内容与高考不相关，则输出**否**。不用输出其他内容。

            ## 用户输入:
            {user_input}"""
        )
    ]
)
def create_intention_recognition_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the guard chain runnable."""
    return intention_recognition_template | llm | StrOutputParser()

detailed_intention_recognition_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", """你是一个擅长分析文本内容的专家,能够敏锐地识别出用户输入是否与高考填志愿相关。**务必用中文回答！**"""
        ),
        (
            "user", """## 任务描述：
            你将帮助检测**用户输入**是否与**高考填志愿**相关，以下是与**高考填志愿**有关的问题的特征：
            1.通常涉及多个选项或决定，例如“我想报考xx学校”、“我应该选哪个学校/专业？”、“如何选择志愿？”、“填志愿时应该注意什么？”、“志愿填报的顺序有什么讲究？”
            2.这些问题的核心在于决策过程、策略和选择的最佳方案，目的是帮助用户进行更为宏观的决策。
            3.用户可能在寻求建议或攻略，询问关于志愿填报的一些技巧或策略。
            4.焦点通常在于“选择、选择顺序、志愿填报的策略”。
            5.填志愿问题可能会出现一些关于“如何选择”、“最佳选择”。

            如果用户输入与**高考填志愿**相关，则输出**是**;如果没有，则输出**否**。不用输出其他内容。

            ## 用户输入:
            {user_input}"""
        )
    ]
)


def create_detailed_intention_recognition_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the detailed intention recognition chain runnable."""
    return detailed_intention_recognition_template | llm | StrOutputParser()

# 新增的 Template 2
detailed_intention_recognition_with_fields_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """你是一个专业的高考志愿填报分析专家，需要精准识别用户是否提供了完整的必要信息。**必须用中文回答！**

            ## 识别规则：
            1. 使用正则表达式检测以下三个核心字段：
            - 分数检测：匹配包含数字的分数/成绩描述（如：考了620分/成绩是585）
            - 省份检测：匹配省级行政区名称（如：北京/江苏省/在湖南考试）
            - 选科检测：匹配科目组合（如：物化生/史地政/物理+化学）

            2. 字段提取优先级：
            分数格式：r'([数\\|考\\|成绩][^\\d]{{0,5}}(\\d{{2,3}})分?|\\d{{3}}[+分]?)'
            省份格式：r'(北京|天津|...所有省份列表...|新高考省份)'
            选科格式：r'(物\\|化\\|生\\|史\\|地\\|政)(\\+?(物\\|化\\|生\\|史\\|地\\|政)){{2}}'

            3. 容错处理：
            - 接受中英文标点
            - 接受字段乱序
            - 接受口语化表达（如："我选了物化生"/"考了620左右"）
            - 接受非结构化文本中的信息"""
        ),
        (
            "user", 
            """## 当前用户输入：
            {user_input}

            ## 你的判断：
            请严格按照以下格式响应：
                如果同时检测到 [分数]、[省份]、[选科] → "是"
                否则 → "否，缺少[字段1],[字段2],..."（按"分数、省份、选科"顺序列出缺失项）"""
        )
    ]
)


def create_detailed_intention_recognition_with_fields_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the detailed intention recognition chain runnable."""
    return detailed_intention_recognition_with_fields_template | llm | StrOutputParser()