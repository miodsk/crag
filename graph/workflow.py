from dotenv import load_dotenv
import os
from langgraph.graph import START,END,StateGraph

from graph.chains.answer_grade import answer_grader
from graph.chains.hallucination_grader import hallucination_grader
from graph.consts import RETRIEVE,GRADE_DOCUMENTS,GENERATE,WEBSEARCH
from graph.nodes import generate, grade_documents, retriever_node, web_search
from graph.state import GraphState
load_dotenv()

def decide_to_generate(state:GraphState) -> bool:
    print("正在判断是否生成答案")
    if state['web_search']:
        print("进行网络搜索")
        return WEBSEARCH
    else:
        print("生成答案")
        return GENERATE
def grade_generation_grounded_in_documents_and_question(state:GraphState):
    print("正在判断幻觉")
    question = state['question']
    documents = state['documents']
    generation = state['generation']
    score = hallucination_grader.invoke(question=question,documents=documents,answer=generation)
    if hallucination_grade := score.binary_score:
        print("生成内容与文档和问题相关")
        score = answer_grader.invoke(question=question,documents=documents,answer=generation)
        if answer_grade := score.binary_score:
            print("答案有用")
            return 'useful'
        else:
            print("答案无用")
            return 'not useful'
    else:
        print("生成答案与文档不相关")
        return "not supported"

workflow = StateGraph(GraphState)
workflow.add_node(RETRIEVE, retriever_node)
workflow.add_node(GRADE_DOCUMENTS,grade_documents)
workflow.add_node(WEBSEARCH,web_search)
workflow.add_node(GENERATE,generate)
workflow.add_edge(START,RETRIEVE)
workflow.add_edge(RETRIEVE,GRADE_DOCUMENTS)
workflow.add_conditional_edges(GRADE_DOCUMENTS,decide_to_generate,{GENERATE:GENERATE,WEBSEARCH:WEBSEARCH})
workflow.add_edge(WEBSEARCH,GENERATE)
workflow.add_edge(GENERATE,END)
workflow.add_conditional_edge(GENERATE,grade_generation_grounded_in_documents_and_question,{
    "useful":END,
    "not useful":WEBSEARCH,
    "not supported":GENERATE
})
app = workflow.compile()
mermaid_graph = app.get_graph().draw_mermaid()

# 打印源码
print("--- Mermaid Graph Code ---")
print(mermaid_graph)
print("--------------------------")

