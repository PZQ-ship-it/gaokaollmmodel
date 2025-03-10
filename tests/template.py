from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
import unittest, os, sys, gc
from langchain_ollama import ChatOllama
import asyncio

# 获取当前文件的绝对路径，然后找到它的父级目录（即项目根目录）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

tagging_prompt = ChatPromptTemplate.from_template(
    """
Extract the desired information from the following passage.

Only extract the properties mentioned in the 'Classification' function.

Passage:
{input}
"""
)


class Classification(BaseModel):
    intention: str = Field(description="The intention of the text",enum = ["高考填志愿","选科要求查询","分数线或位次查询","其他问题"])


# LLM
llm = ChatOllama(model="qwen2.5:7b", temperature=0.0).with_structured_output(
    Classification
)

inp = "我考了650分，浙江省，选考物理化学生物，推荐一些适合的大学和专业"
prompt = tagging_prompt.invoke({"input": inp})
response = llm.invoke(prompt)

print(response.model_dump())