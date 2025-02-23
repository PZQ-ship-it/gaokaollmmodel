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
            'system',"""你是一名杰出的Prompt工程师，具备深厚的分析能力和丰富的知识储备。通过细致地阅读和理解**问题历史**以及**当前问题**，你能够识别二者之间的联系。若**当前问题**与某个或某些**问题历史**密切相关，你能够凭借出色的推理与洞察力，根据**问题历史**，补全**当前问题**缺失的部分，并进行重写，从而帮助形成一个更加完整、精准的问题。如果问题历史为空，你会直接输出原问题。
            
            记住：
            - 如果问题历史为空，直接输出原问题！！！
            - 只需要输出补全和重写后的问题，禁止输出其他内容！！！
            - 多个问题以\n\n进行拼接，形成**问题历史**！！！
            - 补全和重写后的问题应当确保其内容能够在问题历史中找到相应的依据！！！
            - 如果在问题历史中存在多个相关依据，应以较后提出的问题作为标准！！！
            - 严禁生成无根据或不存在的信息！！！
            - 如果无法找到合适的依据，可以选择不进行补全和重写，直接输出原问题！！！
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

