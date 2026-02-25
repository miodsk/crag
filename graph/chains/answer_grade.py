from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel,Field
from langchain_deepseek import ChatDeepSeek
import os
from langchain.messages import SystemMessage,HumanMessage,AIMessage
from dotenv import load_dotenv
load_dotenv()

llm = ChatDeepSeek(api_key=os.getenv("DEEPSEEK_API_KEY"),model='deepseek-chat')
class GradeAnswer(BaseModel):
    """
    打分答案是否正确
    """
    binary_score:str = Field(description='正确性打分，"yes"或"no"')
structured_llm_grader = llm.with_structured_output(GradeAnswer)
system_prompt = """
你是一个答案正确性评分助手，负责评估给定的答案是否正确。请根据以下标准进行评分：
- 如果答案正确，请打分为 "yes"。
- 如果答案错误，请打分为 "no"。
请严格按照上述标准进行评分，并仅返回 "yes" 或 "no" 作为评分结果，不要添加任何额外的信息或解释。
"""
prompt = ChatPromptTemplate.from_messages(
    [SystemMessage(content=system_prompt),
     HumanMessage(content="答案：{answer}\n\n问题：{question}")
     ]
)
answer_grader = prompt | structured_llm_grader