from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable

from src.gaokaollm.utils.tools import clean

# Unified filter template that combines both extraction approaches
unified_filter_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """# 角色设定：你是一个专业的高考志愿填报分析专家，需要按照严格流程从用户输入中提取关键信息。

            # 思维链步骤（CoT）
            请严格按以下步骤处理信息：

            步骤1: 文本预处理
            - 识别输入中的大学、专业、时间、地域、分数、选科关键词
            - 标记可能存在的简称/缩写（如"浙大"→"浙江大学"，"23年"→"2023年"）

            步骤2: 实体识别与补全
            1. 大学处理：
            - 检测到大学简称时自动补全（示例："华师"→"华东师范大学"）
            - 如果大学名称为全称，不做处理，保留原文
            - 如果存在多个大学名称，按逗号分隔

            2. 专业处理：
            - 专业名称不用补全，但可以修正拼写错误
            - 如果存在多个专业名称，按逗号分隔，如 计算机科学与技术,软件工程

            3. 省份处理：
            - 省级行政区简称转全称（示例："浙"→"浙江"）
            - 市级信息仅保留省份（示例："杭州"→"浙江"）
            - 关于考生省份的描述，归类到"省份"字段；对于大学所在省份的描述，归类到"其他信息"字段

            4. 选科处理：
            - 简称解析（如："物化生"→"物理,化学,生物"，"政史地"→"政治,历史,地理"）
            - 标准化选科名称（确保一致性）

            5. 分数处理：
            - 提取数字格式的分数信息
            - 处理口语化表达（如"考了620左右"→"620"）

            6. 年份处理：
            - 识别年份信息（如"2023年"、"23年"）
            - 处理口语化表达（如"去年"→"2023年"）

            7. 其他信息处理：
            - 仅保留用户明确表述的个人偏好
            - 偏好描述需源自原文关键词
            - 禁止推断或补充信息
            - 信息之间用空格分隔

            步骤3: 规则校验
            - 校验字段存在性：
            * 大学未提及→输出"无"
            * 专业未提及→输出"无"
            * 年份缺失→输出"无"
            * 省份未明确→输出"无"（禁止通过大学推断省份，因为我们记录的是考生省份而不是大学省份）
            * 选科缺失→输出"无"
            * 分数缺失→输出"无"
            * 其他信息缺失→输出"无"

            - 格式验证：
            * 年份强制转为4位数字
            * 过滤非相关描述（如"去年"需转为具体年份）
            * 分数保持为纯数字

            # 输出要求
            1. 提取格式：（行与信息的顺序严格对应，每输出一个信息点换一次行）

            思维链步骤（CoT）
            ####
            大学
            专业
            年份
            省份
            选科
            分数
            其他信息

            请确保完整覆盖上述格式的输出"""
                    ),
                    (
                        "user",
                        """## Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Return the answer at the end of the response in the lines after a separator ####.
            ## 格式要求：（行与信息的顺序严格对应）

            思维链步骤（CoT）
            ####
            大学
            专业
            年份
            省份
            选科
            分数
            其他信息

            ## 输入示例：
            我考了620分，想报考浙江大学计算机科学与技术专业，2023年高考，选科物理,化学,生物

            ## 输出示例：
            浙大→浙江大学 计算机科学与技术 620 2023 物理,化学,生物
            ####
            浙江大学
            计算机科学与技术
            2023
            无
            物理,化学,生物
            620
            无,0

            ## 用户输入：
            {user_input}

            ## 你的输出：
            """
        )
    ]
)

def create_filter_generator(llm: BaseLanguageModel) -> Runnable:
    """
    返回统一的过滤器生成器链，同时支持详细格式提取和简明数据格式。
    - 详细格式针对院校、专业等结构化信息
    - 简明格式针对分数、省份、选科等快速处理
    该函数统一了原来的filter_generator和score_filter_generator功能
    """
    return unified_filter_template | llm | StrOutputParser() | clean