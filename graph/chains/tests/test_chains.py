from dotenv import load_dotenv
load_dotenv()
from graph.chains.retrieval_grader import retrieval_grader,GradeDocuments
from ingestion import retriever


def test_retrieval_grader_related():
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_txt = docs[1].page_content
    res:GradeDocuments = retrieval_grader.invoke({
        "question":question,
        "documents":doc_txt
    })
    assert res.binary_score == "yes"

def test_retrieval_grader_no_related():
    question = "Agent Memory"
    docs = retriever.invoke(question)
    doc_txt = docs[1].page_content
    res:GradeDocuments = retrieval_grader.invoke({
        "question":question,
        "documents":doc_txt
    })
    assert res.binary_score == "no"