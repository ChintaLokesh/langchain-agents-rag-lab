
from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()




def run_agent_using_create_agent():
    llm=ChatGoogleGenerativeAI(model='gemini-3.6-flash')
    agent=create_agent(model=llm)
    response=agent.invoke({"messages":[{"role":"user","content": "calculate the number of words in sentence I am a smart learner and can learn the things in no time"}]})
    print(f'final response : {response['messages'][-1].content}')


if __name__ == '__main__':
    run_agent_using_create_agent()