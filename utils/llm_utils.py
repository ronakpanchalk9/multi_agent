from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
load_dotenv()

api_key = os.getenv('OPENAI_API_KEY')

class llm_picker():
    def __init__(self):
        pass

    def agentic_llm(self):
        llm = ChatOpenAI(
            model= 'gpt-6-luna', 
            api_key= api_key)
        return llm

if __name__ == '__main__':
    obj = llm_picker()
    llm_instance= obj.agentic_llm()
    # print(llm_instance.invoke('Hi whats your name?'))