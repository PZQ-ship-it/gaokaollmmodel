from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable
from src.gaokaollm.utils.tools import clean
extract_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """# 角色设定
            你是一个专业的高考志愿填报分析专家，需要按照严格流程从用户输入中提取关键信息。

            # 思维链步骤（CoT）
            请严格按以下步骤处理信息：

            步骤1: 文本预处理
            - 识别输入中的大学、专业、时间、地域关键词
            - 标记可能存在的简称/缩写（如"浙大"→"浙江大学"）

            步骤2: 实体识别与补全
            1. 大学处理：
            - 检测到大学简称时自动补全（示例："华师"→"华东师范大学"）
            - 如果大学名称为全称，不做处理，保留原文
            - 如果存在多个大学名称，按逗号分隔，如 浙江大学,杭州电子科技大学

            2. 专业处理：
            - 专业名称保留原文，不做处理
            - 如果存在多个专业名称，按逗号分隔，如 计算机科学与技术,软件工程

            3. 省份处理：
            - 省级行政区简称转全称（示例："浙"→"浙江"）
            - 市级信息仅保留省份（示例："杭州"→"浙江"）

            步骤3: 规则校验
            - 校验字段存在性：
            * 大学/专业未提及→输出"无"
            * 省份未明确→输出"无"（即使推断可能）
            * 年份缺失→输出"无"
            - 格式验证：
            * 年份强制转为4位数字
            * 过滤非相关描述（如"去年"需转为具体年份）

            步骤4: 信息整合
            - 其他信息字段需满足：
            1. 仅保留用户明确表述的个人信息
            2. 偏好描述需源自原文关键词
            3. 禁止推断或补充信息

            # 输出要求
            最终输出必须严格遵循以下格式（包括空行）：
            大学：... 
            专业：...
            年份：...
            省份：...
            其他信息：...

            请用中文输出，确保字段顺序正确，不要添加任何额外内容！"""
        ),
        (
            "user",
            """处理过程示例（仅供理解任务用）：
            [输入] "想问下华师计算机专业在沪2023录取线，我是选考物理的"
            [分析]
            1. 大学识别："华师"→"华东师范大学"
            2. 省份转换："沪"→"上海"
            3. 年份提取：明确"2023"
            4. 其他信息："选考物理"
            →
            大学：华东师范大学
            专业：计算机
            年份：2023
            省份：上海
            其他信息：选考物理

            请处理以下真实输入：
            ## 用户输入：
            {user_input}

            ## 你的任务：
            按照上述步骤生成最终输出（不要写思考过程）"""
        )
    ]
)

def create_score_filter_generator(llm: BaseLanguageModel) -> Runnable:
    """return the score filter generator chain runnable."""
    return extract_template | llm | StrOutputParser() | clean