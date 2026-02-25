from langchain_milvus import Milvus
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os
proxies = {
    "http": "http://127.0.0.1:7890",
    "https": "http://127.0.0.1:7890",
}
load_dotenv()
embeddings = ZhipuAIEmbeddings(api_key=os.getenv("ZHIPU_API_KEY"),model='embedding-3', dimensions=2048)
urls=[
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
"https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/"
]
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
if __name__ == "__main__":
    docs = [WebBaseLoader(url,requests_kwargs={"proxies":proxies}).load() for url in urls]
    docs_list = [item for sublist in docs for item in sublist]
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)
    docs_splits = text_splitter.split_documents(docs_list)
    batch_size = 50
    if docs_splits:
        print(f"在分批存入 {len(docs_splits)} 条数据...")
        for i in range(0, len(docs_splits), batch_size):
            batch = docs_splits[i: i + batch_size]
            vectorstore.add_documents(batch)
            print(f"已存入 {i + batch_size} 条数据")
