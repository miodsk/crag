from langchain_core.output_parsers import StrOutputParser
from langchain_deepseek  import ChatDeepSeek
from dotenv import load_dotenv
import os
load_dotenv()
from langsmith import Client
client = Client()
prompt = client.pull_prompt("rlm/rag-prompt")
llm = ChatDeepSeek(api_key=os.getenv("DEEPSEEK_API_KEY"),model='deepseek-chat')
generation_chain = prompt | llm | StrOutputParser()
# print(f'Prompt template variables: {prompt.input_variables}')
print(f'Prompt template variables: {prompt.input_variables}')
