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
            Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Return the answer at the end of the response after a separator ####.
            1. 对话历史分析：总结最近3轮对话的关键信息（如提到的学校、省份、年份）
            - 示例推导："用户前两轮询问了浙江大学某年分数线，当前问题中的‘它’应指代浙江大学"

            2. 指代消解：检测当前问题中的代词（它/他们/该政策），明确指代对象，确保改写后问题不含代词，但不要替换实体名词
            - 错误示例："‘它的选科要求’❌（未指明学校）"
            - 正确改写："浙江大学的选科要求"✅

            3. 意图推断：结合关键词判断问题类型：
            - 分数线类：包含"分数/录取线/最低分"等
            - 选科类：包含"科目要求/必选/选考"等 
            - 志愿填报类：包含"填报/志愿/专业"等 ！！注意，志愿填报类问题不要把用户历史中的学校实体加入改写结果
            - 政策类：包含"新政策/改革/调整"等
            - 地域类：包含"省份/地区/本地"等
            - 时间类：包含"今年/去年/近几年"等,请注意，当前是2025年，所以最新的数据是2024年
            - 其他类：不包含上述任何类别的，直接按照用户问题输出改写结果

            4. 生成约束：确保改写后问题满足：
            - 包含实体 + 意图
            - 不缩小问题范围，如果用户没有限定时间、地点等信息，不要添加约束
            - 如果用户输入仅提供实体，无明确意图，请保留实体信息，并从上下文中推断意图

            # 输出格式
            Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Return the answer at the end of the response after a separator ####.

            """
        ),
        (
            'user',"""补全和重写后的问题应当确保其内容能够在问题历史中找到相应的依据！！！严禁生成无根据或不存在的信息！！！
            
            Example:
            ### 问题历史：
            - 用户：复旦大学去年的录取政策
            - 用户：上海交通大学在江苏的分数线
            - 用户：比较这两所学校的优势专业
            - 用户：浙江大学对选科的具体要求
            - 用户：这些学校的就业率数据
            
            ### 当前问题：
            它们的近三年分数线？
        
            ### 回答：    
            复旦大学/上海交大/浙大
            它们→复旦+上海交大+浙大
            分数线+时间维度
            多实体+时间范围
            
            #### 复旦大学、上海交通大学、浙江大学2022，2023，2024的分数线是多少？
            现在请你按照上述步骤，对以下问题进行改写：
            ### 问题历史：
            {history}
            
            ### 当前问题：
            {user_input}
            
            """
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


# 构造拦截 prompt 模板
# 按照阶段一和阶段二的规则，当检测到用户输入满足社交型对话或否定条件时，
# 直接返回预设回复；否则可进入事务型处理流程（此处只作为拦截链，直接返回拦截回复）。
intercept_template: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
             # 角色设定:你是一个对话识别专家，任务是根据用户输入特征，判断是否是社交型对话，输出是或否的判断结果。
             
             #拦截规则：

            社交型对话拦截
            - 特征：含问候语（比如：你好、在吗）、告别语（比如：谢谢、再见）、无实质问题 
            - 输出：是

            过于宽泛的问题拦截
            - 特征：你能帮我吗、你知道吗、你懂吗、你会吗、你可以吗、你会做吗、你能做什么，无实质信息
            - 输出：是

            完全不知所云的输入拦截
            - 特征：乱码、无意义字符(拼音不在此列，请根据拼音可能的含义去理解)、无法解析的语句、不在100-900之间的纯数字
            - 输出：是

            事务型对话放行
            - 特征：含政策名称、分数数据、策略动词（影响、建议、对比）、实质问题、含领域实体词（院校、专业、政策、分数线、省份、选科、年份等，允许容错和口语化表达）  
            - 输出：否
            """
        ),
        (
            "user",
            """
            ### 用户输入：
            {user_input}

            ### 请判断：   
            """
        )
    ]
)

def create_intercept_generator(llm: BaseLanguageModel) -> "BaseLanguageModel":
    """
    创建一个拦截生成器，用于判断用户输入是否满足不需要改写的条件，
    满足时直接返回预设社交回复，否则返回空字符串，供后续流程判断。
    """
    # 利用链式操作：模板 -> LLM -> 输出解析器 -> 清理函数
    return intercept_template | llm | StrOutputParser() | clean


summary_template = ChatPromptTemplate.from_messages(
    [
        (
            'system',
            """
            # 角色设定
            高考对话摘要专家，负责将最近3轮内的对话压缩为一个结构化摘要

            # 思维链步骤（CoT）
            请按以下步骤思考后输出结果：
            1. 对话历史分析：总结最近3轮对话的关键信息（如提到的学校、省份、年份、专业）
            2. 摘要生成：根据对话历史，输出一个结构化的摘要，包括各类信息的提取和整合
            
            """
        ),
        (
            'user',
            """
            # 输出格式
            生成摘要开头，格式严格遵循以下：

            [对话摘要]
            ...

            ### 对话历史：
            {history}

            ### 请严格按照输出格式要求输出摘要：
            """
        )
    ]
)

def create_summary_generator(llm: BaseLanguageModel):
    """
    创建一个摘要生成器，用于将多轮对话历史压缩为结构化摘要。
    """
    return summary_template | llm | StrOutputParser() | clean