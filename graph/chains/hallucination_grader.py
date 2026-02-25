import os
from dotenv import load_dotenv
load_dotenv()
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel,Field
from langchain_core.prompts import ChatPromptTemplate
from langchain.messages import SystemMessage,HumanMessage,AIMessage
from langchain_core.runnables import RunnableSequence
llm = ChatDeepSeek(api_key=os.getenv("DEEPSEEK_API_KEY"),model='deepseek-chat')

class GradeHallucination(BaseModel):
    """
    打分文档是否为hallucination
    """
    binary_score:bool = Field(description='hallucination打分，"yes"或"no"')


structured_llm_grader = llm.with_structured_output(GradeHallucination)
system_prompt = """你是一名专业的评分员，负责评估训练模型生成的回答是否基于提供的检索文档。
你的目标是判断回答中是否存在“幻觉”：
1. 如果回答中的所有事实都能在检索文档中找到依据，评分输出为 'yes'。
2. 如果回答中包含文档之外的信息，或者与文档事实相违背，评分输出为 'no'。

不要包含任何解释，只提供 'yes' 或 'no' 的评分。"""
prompt = ChatPromptTemplate.from_messages(
    [SystemMessage(content=system_prompt),
     HumanMessage(content="检索文档：{documents}\n\n回答：{answer}")
     ])
hallucination_grader: RunnableSequence = prompt | structured_llm_grader