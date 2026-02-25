from graph.state import GraphState
from ingestion import retriever
from typing import Any,Dict

def retrieve(state: GraphState) -> Dict[str, Any]:
    """
    检索相关文档
    """
    question = state['question']
    docs = retriever.invoke(question)
    return {"documents": docs,"question":question}