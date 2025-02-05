from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import BaseTransformOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable

filter_template = ChatPromptTemplate.from_messages(
       [
        (
            "system", 
            """你是一个专业的高考志愿填报分析专家，需要精准识别用户提供的分数和省份信息，并生成一个摘要，体现用户提供的其他个人信息和偏好信息。**必须用中文回答！**

            ## 识别规则：
            1. 提取分数信息：分数应该为一个数字。
            2. 提取省份信息：省份应该为一个编号，映射关系如下：
            北京: 1, 天津: 2, 河北: 3, 山西: 4, 内蒙古: 5, 辽宁: 6, 吉林: 7, 黑龙江: 8, 上海: 9, 江苏: 10, 浙江: 11, 安徽: 12, 福建: 13, 江西: 14, 山东: 15, 河南: 16, 湖北: 17, 湖南: 18, 广东: 19, 广西: 20, 海南: 21, 重庆: 22, 四川: 23, 贵州: 24, 云南: 25, 西藏: 26, 陕西: 27, 甘肃: 28, 青海: 29, 宁夏: 30, 新疆: 31, 台湾: 32, 香港: 33, 澳门: 34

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

            ## 你的任务：
            1. 提取分数字段，确保分数为一个数字。
            2. 提取省份字段，并将省份名称映射为编号。
            3. 将其余信息生成一个摘要，体现用户提供的其他个人信息和偏好信息。

            请严格按照以下格式响应：
            分数: [分数]
            省份: [省份编号]
            其他信息: [摘要]"""
        )
    ]
)

def create_filter_generator(llm: BaseLanguageModel) -> Runnable:
    """return the guard chain runnable。"""
    return filter_template | llm | StrOutputParser()