from typing import Any,Dict
from langchain_core.documents import Document
from graph.state import GraphState
from tavily import TavilyClient
from dotenv import load_dotenv
import os
load_dotenv()

tavily  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


def web_search(state: GraphState) -> Dict[str, Any]:
    """
    进行网络搜索并将其转换为 LangChain Document 格式
    """
    question = state['question']
    documents = state['documents']
    print(f'--- 正在进行网络搜索: {question} ---')

    # 1. 执行搜索 (注意：tavily.search 返回的是一个包含 'results' 键的字典)
    search_response = tavily.search(query=question, max_results=3)

    # 2. 从 JSON 的 'results' 列表中提取数据
    search_results = search_response.get('results', [])
    for result in search_results:
        # 3. 字段映射修正：使用 'content' 和 'url'
        doc = Document(
            page_content=result['content'],
            metadata={
                'source': result['url'],
                'title': result.get('title', '')  # 建议把标题也带上，方便后续展示
            }
        )
        if documents is None:
            documents = [doc]
        else:
            documents.append(doc)

    # 4. 返回符合 GraphState 结构的字典
    # 这里的 documents 会覆盖或追加到 state 中的 documents 列表
    return {'documents': documents, 'question': question}

if __name__ == "__main__":
    print(web_search({
        'question':'如何使用langchain',
        "documents":None
    }))
