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
            # 角色设定:你是一个高考政策分析专家，任务是通过分析多轮对话历史，精准改写用户当前问题以消除歧义。特别注意识别分数查询、选科要求、政策对比三类核心意图。

            # 思维链步骤（CoT）
            请按以下步骤思考后输出结果：
            1. 对话历史分析：总结最近3轮对话的关键信息（如提到的学校、省份、年份）
            - 示例推导："用户前两轮询问了浙江大学2023分数线，当前问题中的‘它’应指代浙江大学"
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
            - 包含完整实体（如学校+省份+年份）
            - 不同改写侧重不同意图维度（如时间对比、地区对比）

            # 输出格式
            生成3种改写及假设性答案开头，格式严格遵循：

            [思考过程]
            步骤1: 分析结论
            步骤2: 消解结果
            步骤3: 意图类型判断
            改写1: 明确包含实体和意图的问题
            假设回答1开头: "根据年份、省份、政策，..."（至少包含一个关键数据）
            改写2: 不同角度的同意图问题
            假设回答2开头: "关于学校、科目要求..."
            改写3: 跨年份/省份的对比型问题
            假设回答3开头: "比较年份1与年份2..."


            [历史对话]  
            用户: 浙江大学计算机专业录取分数线是多少？  
            系统: 2023年浙江大学计算机类专业在多数省份录取线超650分  
            用户: 在浙江省的分数线呢？  

            # 正确生成示例  
            [思考过程]  
            步骤1: 用户首轮咨询浙江大学计算机专业全国线  
            步骤2: "浙江省的分数线"特指同一专业省内录取标准  
            步骤3: 意图类型=分数线类+地域类  
            ---  
            改写1: 浙江大学计算机专业对本省（浙江）考生是否有更低的录取标准？  
            假设回答1开头: "根据2023年招生数据，浙江大学计算机类在浙江省最低录取分为638分，比外省平均低12分..."  
            ---  
            改写2: 近三年浙江大学计算机专业在浙江的分数线波动趋势  
            假设回答2开头: "2021-2023年该专业在浙录取线分别为632、640、638分，呈现..."  
            ---  
            改写3: 浙江本省招生人数是否影响计算机专业分数线？  
            假设回答3开头: "2023年浙江大学在浙投放计算机专业名额增加15%，导致分数线较去年下降2分..."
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
你是一个高考问题聚合专家。请根据下面提供的多个改写版本信息，将其聚合成一个最终的用户问题。要求：
1. 综合所有改写版本中的关键信息；
2. 保证问题含有完整的实体和背景信息；
3. 避免冗余，输出一个清晰、准确的问题。
            """
        ),
        (
            "user",
            """
以下为改写版本信息：
{rewrites}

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