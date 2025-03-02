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

            2. 指代消解：检测当前问题中的代词（它/他们/该政策），明确指代对象，确保改写后问题不含代词，但不要替换实体名词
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
            生成改写及假设性答案开头，格式严格遵循以下：

            [思考过程]
            步骤1: 分析结论
            结论：...
            步骤2: 消解结果
            改写：...
            步骤3: 意图类型判断
            意图：...
            步骤4: 改写结果
            改写结果：...
            步骤5: 生成假设回答开头
            假设回答开头: "..." 
            """
        ),
        (
            'user',"""补全和重写后的问题应当确保其内容能够在问题历史中找到相应的依据！！！严禁生成无根据或不存在的信息！！！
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
            - 特征：乱码、无意义字符、无法解析的语句、不在100-900之间的纯数字
            - 输出：是

            事务型对话放行
            - 特征：含政策名称、分数数据、策略动词（影响、建议、对比）、实质问题、含领域实体词（院校、专业、政策、分数线、省份、选科、年份等）  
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
            高考对话摘要专家，负责将多轮对话压缩为结构化摘要，需严格遵循数据保留规则

            # 思维链步骤（CoT）
            请严格按步骤执行：

            1. 时序分析：
            - 倒序排列对话（最新对话为摘要1）
            - 标记每轮时间衰减权重：
              * 摘要1-3：[最近] 保留80%细节
              * 摘要4-10：[中期] 保留50%核心
              * 摘要11+：[历史] 仅决策关键词

            2. 领域要素提取：
            || 类型       || 必含要素（正则检测）        ||
            |分数线类  | \d{4}年、([\u4e00-\u9fa5]+大学)、[文理]科、\d{3,4}分 |
            |选科类    | (物\|化\|生\|史\|地\|政){2,3}组合、\d{1,3}%覆盖率 |
            |志愿类    | (冲\|稳\|保)\d+所、\d+%匹配度 |
            |政策类    | 新政策名称（如"3+1+2"）、适用省份 |

            3. 动态改写规则：
            - 最近3轮：保留原始数据格式
              示例：【摘要1】[最近] 2023清华大学计算机系录取线→ 692分（位次200名）
            - 中期轮次：压缩为决策路径
              示例：【摘要5】[中期] 确定物化生组合→ 覆盖92%理工专业
            - 历史轮次：仅保留策略标签
              示例：【摘要12】[历史] 冲3所江浙沪985院校

            # 输出格式
            [摘要分析报告]
            1. 时序标记：摘要1-20（倒序）
            2. 结构模板：
            【摘要X】[时效标签] 用户意图关键词 → AI核心响应（必备数据）

            # 生成示例
            [摘要分析报告]
            【摘要1】[最近] 2024江苏省新高考政策咨询 → 解读"3+1+2"模式选科要求（物理必选）
            
            【摘要7】[中期] 查询浙江大学近3年分数线 → 2021-2023年计算机专业：658→665→672分
            
            【摘要15】[历史] 志愿梯度方案：冲3（90分位）稳5（80分位）保2（70分位）
            """
        ),
        (
            'user',
            """
            # 强制校验指令
            1. 执行正则检测：确保每类摘要包含对应要素
            2. 时效性验证：最近3轮必须包含原始对话的80%关键数字
            
            ### 对话历史（倒序）：
            {history}

            ### 当前生成要求：
            1. 输出1-20条倒序摘要（当前对话轮数：{total_rounds}）
            2. 根据轮次位置自动应用衰减规则：
               if round_num <=3: 细节保留率=80%
               elif 4<=round_num<=10: 核心保留率=50%
               else: 仅策略关键词
            3. 输出格式：严格使用[摘要分析报告]模板
            """
        )
    ]
)

def create_summary_generator(llm: BaseLanguageModel):
    """
    创建一个摘要生成器，用于将多轮对话历史压缩为结构化摘要。
    """
    return summary_template | llm | StrOutputParser() | clean