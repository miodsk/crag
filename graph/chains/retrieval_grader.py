from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel,Field
from langchain_deepseek import ChatDeepSeek
import os
from langchain.messages import SystemMessage,HumanMessage,AIMessage
from dotenv import load_dotenv
load_dotenv()

llm = ChatDeepSeek(api_key=os.getenv("DEEPSEEK_API_KEY"),model='deepseek-chat')

class GradeDocuments(BaseModel):
    """
    打分文档是否与问题相关
    """
    binary_score:str = Field(description='相关性打分，"yes"或"no"')

structured_llm_grader = llm.with_structured_output(GradeDocuments)
system_prompt = """
你是一个文档相关性评分助手，负责评估给定的文档是否与用户的问题相关。请根据以下标准进行评分：
- 如果文档内容直接回答了用户的问题，或者提供了与问题相关的信息，请打分为 "yes"。
- 如果文档内容与用户的问题无关，请打分为 "no"。
请严格按照上述标准进行评分，并仅返回 "yes" 或 "no" 作为评分结果，不要添加任何额外的信息或解释。
"""
prompt = ChatPromptTemplate.from_messages(
    [SystemMessage(content=system_prompt),
     HumanMessage(content="相关的文档：{documents}\n\n用户的问题：{question}")
     ])
retrieval_grader = prompt | structured_llm_grader
