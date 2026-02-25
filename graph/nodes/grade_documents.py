from typing import Any,Dict
from graph.chains.retrieval_grader import  retrieval_grader
from graph.state import GraphState


def grade_documents(state:GraphState) -> Dict[str,Any]:
    """
    对检索到的文档进行打分
    - Args:
        - state: GraphState
    - Returns:
        - Dict[str,Any]: 打分结果
    """
    print('正在检查相关性')
    question = state['question']
    documents = state['documents']
    filtered_docs = []
    web_search = False
    for doc in documents:
        score = retrieval_grader.invoke({
            'question':question,
            'documents':doc.page_content
        })
        grade = score.binary_score
        if grade.lower() == 'yes':
            filtered_docs.append(doc)
            print(f"相关")
        else:
            print(f"不相关")
            web_search = True
            continue

    return {'documents': filtered_docs, 'web_search': web_search, 'question': question}
