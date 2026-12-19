from google.genai import Client
from google.genai.types import GenerateContentConfig
import re
import os 
from dotenv import load_dotenv
from langchain_tavily import TavilySearch


load_dotenv()




MAX_ITERATIONS = 10
client_obj=Client()

def get_temperature(question:str):
    """ Method used to get the temperature by using the city"""
    tool=TavilySearch()
    result=tool.invoke({"query":question})
    return f"{result}"


TOOLS={
    "get_temperature":get_temperature
}

TOOL_DESCRIPTIONS = """
- get_temperature(question: str) -> str
    Return current weather for a city. Example: get_temperature("Chennai")
"""

SYSTEM_PROMPT = f"""You are a ReAct agent that solves problems step by step.

Tools available:
{TOOL_DESCRIPTIONS}

Format (follow exactly):

Thought: <reasoning>
Action: <tool_name>
Action Input: <input string>

After Action, STOP. The system replies with:

Observation: <result>

Continue with another Thought/Action, or finish:

Thought: I now know the final answer.
Final Answer: <answer>

Rules:
- One Thought + Action per turn, then wait.
- Action must be one of: {list(TOOLS.keys())}
- Action Input is a plain string (no quotes).
- Never invent Observations.
"""

def parse_response(text:str):
    if m:=re.search(r'Final Answer:\s*(.+)',text,re.DOTALL):
        return "final", m.group(1).strip()

    a=re.search(r'Action:\s(.+)',text)
    i =re.search(r'Action Input:\s(.+)',text)

    if a and i:
        return "action", a.group(1).strip(),i.group(1).strip().strip('"').strip("'")

    return "error", "Could not parse Action or Final Answer."

def run_agent(question:str):
    chat=client_obj.chats.create(model="gemini-3.6-flash",
                                 config=GenerateContentConfig(system_instruction=SYSTEM_PROMPT,
                                                              temperature=0,
                                                              stop_sequences=['Observation:'])
                                 )

    # chat=client_obj.chats.create(model ="gemini-3.6-flash",
    #                          config = GenerateContentConfig(system_instruction=SYSTEM_PROMPT,temperature=0,stop_sequences=['Observation:']))

    response=chat.send_message(question)

    for iteration in range(MAX_ITERATIONS):
        response_as_text=response.text
        parsed_response=parse_response(response_as_text)

        if parsed_response[0] == "final":
            final_answer=parsed_response[1] 
            break
        if parsed_response[0] =="error":
            final_answer = parsed_response[1]
            break

        _,name,args=parsed_response

        if name in TOOLS:
            try:
                observation=TOOLS[name](args)
                response=chat.send_message(observation)
                print(f'Tool response as text:{response.text}')
            except Exception as e:
                print(f'unable to execute the tool : {name}')
                print(f'exception occured:{e}')


        else:
            print(f'Tool with name :{name} is not available and available tools are :{TOOLS.keys()}')

    else:
        print(f'unable to find the answer as the number of iterations completed ')
        final_answer= f'unable to find the answer as the number of iterations completed '

    return final_answer


if __name__ =="__main__":
    print(run_agent("what is the climate in chennai now"))





    