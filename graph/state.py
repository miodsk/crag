from typing import List,TypedDict,Annotated
from langchain_core.documents import Document

class GraphState(TypedDict):
    """
    图状态
     - question: 问题
     - web_search: 是否需要进行网络搜索
     - generation: LLM生成的内容
     - documents: 相关文档列表
    """
    question: str
    web_search: bool
    generation: str
    documents: List[Document]