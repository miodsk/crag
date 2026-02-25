from langchain_milvus import Milvus
from langchain_community.embeddings import ZhipuAIEmbeddings
from dotenv import load_dotenv
import os
from graph.state import GraphState
from typing import Any,Dict
load_dotenv()
embeddings = ZhipuAIEmbeddings(api_key=os.getenv("ZHIPU_API_KEY"),model='embedding-3', dimensions=2048)
vectorstore = Milvus(
    embedding_function=embeddings,       # 1. 嵌入模型（必填）
    collection_name="crag",    # 2. 集合名称
    connection_args={                    # 3. 连接细节
        "host": "127.0.0.1",
        "port": "19530",
        "user": "",                      # 默认未开启验证可留空
        "password": "",
        "secure": False  ,                # 是否使用 SSL             # 数据库名称，默认为 "default"
    },
    index_params={"index_type": "IVF_FLAT", "metric_type": "L2", "params": {"nlist": 1024}}, # 4. 索引参数
    search_params={"metric_type": "L2", "params": {"nprobe": 10}},                          # 5. 搜索参数
    drop_old=False,                      # 6. 是否覆盖同名集合
    auto_id=True                         # 7. 是否自动生成 ID
)
retriever = vectorstore.as_retriever()

# 2. 在节点函数内部调用
def retriever_node(state: GraphState) -> Dict[str, Any]:
    question = state['question']
    # 使用标准化接口进行检索
    print(f'DEBUG: retriever_node called with question: {question}')
    docs = retriever.invoke(question)
    print(f'DEBUG: retriever_node returning dict with {len(docs)} docs')
    return {"documents": docs, "question": question}
