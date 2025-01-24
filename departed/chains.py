from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama.llms import OllamaLLM

llm = OllamaLLM(model="llama3:8b")

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是一个高考辅助智能系统，你将结合以下检索结果和你自身的知识库，对用户的问题进行全面解答。请根据问题的内容，综合运用你对高中知识的理解、检索到的信息，并做出合理的推理与解答，确保答案准确、详细且清晰。"""
        ),
        (
            "user",
            """检索结果：{rag_result}\n
            用户问题：{user_input}\n
            请注意：
            1.用中文回答，不要出现英文。
            2.你应结合检索结果中提到的信息来补充和拓展自己的知识库。
            3.回答应包含必要的步骤、推理和例子（如果适用），确保能够清晰、准确地解答用户的问题。
            4.在回答时，要确保语言简明易懂，便于理解。"""
        )
    ]
)

chain = prompt | llm | StrOutputParser()