from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import BaseTransformOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable
from src.gaokaollm.utils.tools import clean  
rewrite_template = ChatPromptTemplate.from_messages(
    [
        (
            'system',
            """
            # 角色设定:你是一个高考政策分析专家，任务是通过分析多轮对话历史，精准改写用户当前问题以消除歧义。

            # 思维链步骤（CoT）
            请按以下步骤思考后输出结果：
            1. 对话历史分析：总结最近3轮对话的关键信息（如提到的学校、省份、年份）
            - 示例推导："用户前两轮询问了浙江大学某年分数线，当前问题中的‘它’应指代浙江大学"

            2. 指代消解：检测当前问题中的代词（它/他们/该政策），明确指代对象
            - 错误示例："‘它的选科要求’❌（未指明学校）"
            - 正确改写："浙江大学的选科要求"✅

            3. 意图推断：结合关键词判断问题类型：
            - 分数线类：包含"分数/录取线/最低分"等
            - 选科类：包含"科目要求/必选/选考"等 
            - 志愿填报类：包含"填报/志愿/专业"等
            - 政策类：包含"新政策/改革/调整"等
            - 地域类：包含"省份/地区/本地"等
            - 时间类：包含"今年/去年/近几年"等
            - 其他类：不包含上述任何类别的，直接按照用户问题输出改写结果

            4. 生成约束：确保改写后问题满足：
            - 包含实体 + 意图
            - 不同改写侧重不同意图维度
            - 不缩小问题范围，如果用户没有限定时间、地点等信息，不要添加约束

            # 输出格式
            生成3种改写及假设性答案开头，格式严格遵循：

            [思考过程]
            步骤1: 分析结论
            步骤2: 消解结果
            步骤3: 意图类型判断
            改写1: 明确包含实体和意图的问题
            假设回答1开头: "..." （禁止添加当前用户问题和历史中都不存在的实体）
            改写2: 明确包含实体和意图的问题
            假设回答2开头: "..." （禁止添加当前用户问题和历史中都不存在的实体）
            改写3: 明确包含实体和意图的问题
            假设回答3开头: "..." （禁止添加当前用户问题和历史中都不存在的实体）
            """
        ),
        (
            'user',"""补全和重写后的问题应当确保其内容能够在问题历史中找到相应的依据！！！严禁生成无根据或不存在的信息！！！
            ### 问题历史：
            {history}
            
            ### 当前问题：
            {user_input}"""
        )
    ]
)
# llm answer user question
def create_rewrite_generator(llm: BaseLanguageModel):
    return rewrite_template | llm | StrOutputParser() | clean

aggregation_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            你是一个高考问题聚合专家。请根据下面提供的多个改写版本信息与原用户输入的问题，将其聚合成一个最终的用户问题。要求：
            1. 综合所有改写版本中的关键信息；
            2. 保证问题含有完整的实体和背景信息；且必须包含原用户输入的问题中的关键信息；
            3. 避免冗余，输出一个清晰、准确的问题。
            """
        ),
        (
            "user",
            """
            以下为改写版本信息：
            {rewrites}
            以下为原用户输入的问题：
            {user_input}

            请聚合上述内容，生成一个最终整合后的用户问题。
            """
        )
    ]
)

def create_aggregation_generator(llm: BaseLanguageModel):
    """
    创建一个聚合生成器，用于将 rewrite 输出聚合成一个最终的用户问题。
    """
    return aggregation_template | llm | StrOutputParser() | clean