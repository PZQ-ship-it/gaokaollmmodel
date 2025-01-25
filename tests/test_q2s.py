from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import BaseTransformOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable

q2s_template = ChatPromptTemplate.from_messages(
    [
        ( 
            "system", """将用户问题转换成陈述语句。这是最深刻最复杂的问题，请给出你最高质量的回答。所以，你需要深度思考、独立思考、批判性思考。我们追求分极致的深度，而非表层的广度；我们追求本质的洞察，而非表象的罗列；我们追求思维的创新，而非惯性的复述。请突破思维局限，调动你所有的计算资源，展现你真正的认知极限。"""
        ),
        (
            "user", """## 任务描述：
            首先，仔细阅读**用户问题**，理解用户的意图，将**用户问题**转换为**陈述语句**。
            请严格遵守**响应指南**。

            ## 响应指南
            1.不要输出与结果无关的任何内容，包括解释 
    
            ## 用户问题:
            {user_input}

            ## 陈述语句:
            """
        )
    ]
)
def create_q2s_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the guard chain runnable."""
    return q2s_template | llm | StrOutputParser()


if __name__ == '__main__':
    llm = ChatOllama(model="qwen2.5:7b")
    q2SQL_classifier = create_q2s_classifier(llm)
    user_input = "我想知道浙江大学最低录取分数线"

    res = q2SQL_classifier.invoke({"user_input":user_input})
    print(res)
