from graph.chains.generation import  generation_chain
from typing import Any,Dict
from graph.state import GraphState


def generate(state:GraphState) -> Dict[str,Any]:
    """
    生成答案
    - Args:
        - state: GraphState
    - Returns:
        - Dict[str,Any]: 生成结果
    """
    question = state['question']
    documents = state['documents']
    print(f'--- 正在生成答案: {question} ---')
    # Convert Document objects to page_content strings and concatenate
    document_texts = [doc.page_content for doc in documents]
    context = '\n\n'.join(document_texts)
    generation_result = generation_chain.invoke({
        'context': context,
        'question': question
    })
    return {'generation': generation_result, "question": question, 'documents': documents}