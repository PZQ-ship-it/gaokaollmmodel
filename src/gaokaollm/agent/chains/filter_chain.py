from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import BaseTransformOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable

from src.gaokaollm.utils.tools import clean

filter_template = ChatPromptTemplate.from_messages(
       [
        (
            "system", 
            """你是一个专业的高考志愿填报分析专家，需要精准识别用户提供的分数和省份信息，并生成一个摘要，体现用户提供的其他个人信息和偏好信息。**必须用中文回答！**

            ## 识别规则：
            1. 提取分数信息：分数应该为一个数字。
            2. 提取省份信息：省份应该为一个字符串，省份名字表如下：
            北京, 天津, 河北, 山西, 内蒙古, 辽宁, 吉林, 黑龙江, 上海, 江苏, 浙江, 安徽, 福建, 江西, 山东, 河南, 湖北,湖南, 广东, 广西, 海南, 重庆, 四川, 贵州, 云南, 西藏, 陕西, 甘肃, 青海, 宁夏, 新疆, 台湾, 香港, 澳门

            3. 容错处理：
            - 接受中英文标点
            - 接受字段乱序
            - 接受口语化表达（如："我选了物化生"/"考了620左右"），特别是科目，接受简写和简称（如："物化生"代表"物理、化学、生物"，"政史地"代表"政治、历史、地理"）
            - 接受非结构化文本中的信息"""
        ),
        (
            "user", 
            """## 当前用户输入：
            {user_input}

            ## 你的任务：
            1. 提取分数字段，确保分数为一个数字。如果没有分数信息，输出None。
            2. 提取省份字段。如果没有省份信息，输出None。
            3. 提取选科信息，每一科目之间用英文逗号隔开。如果没有选科信息，输出None。选科可以是物理、化学、生物、政治、历史、地理、技术中的一个或多个,如果没有选科信息，输出None。
            3. 将其余信息生成一个摘要，体现用户提供的其他个人信息和偏好信息，拆分成独立的信息点，每个信息点之间用空格隔开；如果没有其他信息，输出None。
            4. 其余信息拆分成的信息点之间，插入一个权重信息，和专业偏好有关的其他信息权重为2，和专业偏好无关的其他信息权重为1，权重和信息点之间用逗号隔开

            请严格按照以下格式响应：
            分数 省份 选科信息 其他信息的摘要,权重
            示例输入1：
            我考了664分，我是北京的，我选了物理、化学、生物，我偏好金融类专业，我偏好北方的学校
            示例输出1：
            664 北京 物理,化学,生物 偏好金融类专业,2 偏好北方的学校,1
            示例输入2：
            我考了664分，我是北京的，我选了理化生
            示例输出2：
            664 北京 物理,化学,生物 None
            示例输入3：
            我考了664分
            示例输出3：
            664 None None None
            示例输入4：
            我是北京的
            示例输出4：
            None 北京 None None
            示例输入5：
            我选了物化生
            示例输出5：
            None None 物理,化学,生物 None
           """
        )
    ]
)

def create_filter_generator(llm: BaseLanguageModel) -> Runnable:
    """return the guard chain runnable。"""
    return filter_template | llm | StrOutputParser() | clean    # 加入clean函数后处理deepseek-r1