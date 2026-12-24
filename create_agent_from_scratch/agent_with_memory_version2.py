
from google.genai import types
from google.genai import Client
from google.genai.types import GenerateContentConfig
from langchain_tavily import TavilySearch
import re
import sys
import os 
from dotenv import load_dotenv

load_dotenv()
client_obj=Client()

def get_real_time_answer_to_user_input(question:str):
    """ Method used to get the real time answer to user input
    Input :question : question asked by user
    
    """
    tool=TavilySearch()
    result=tool.invoke({"query":question})
    return f"{result}"


TOOLS={
    "get_real_time_answer_to_user_input":get_real_time_answer_to_user_input
}

MAX_ITERATIONS= 10
TOOL_DESCRIPTIONS = """
- get_real_time_answer_to_user_input(question: str) -> str
    Return the real time answer . Example: get_real_time_answer_to_user_input("what is the weather in chennai")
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
    if m:=re.search(r"Final Answer:\s*(.+)",text,re.DOTALL):
        return "final",m.group(1).strip()
    a = re.search(r"Action:\s*(.+)",text)
    i = re.search(r'Action Input:\s*(.+)',text)
    if i and a:
        return "action",a.group(1).strip(),i.group(1).strip().strip("'").strip('"')
    return "error","unable to parse Action or Final answer"


def add_message(history:list,role:str,text:str):
    history.append(
        types.Content(
            role=role,
            parts=[types.Part.from_text(text=text)]
            )
            )

def run_agent_with_memory(question:str,history:list):
    add_message(history,"user",question)
    turn_messages=list(history)
    for _ in range(MAX_ITERATIONS):
        response=client_obj.models.generate_content(
            model ="gemini-3.6-flash",
            contents=turn_messages,
            config=GenerateContentConfig(system_instruction=SYSTEM_PROMPT,
                                        temperature=0,
                                        stop_sequences=['Observation:'] )
        )

        response_as_text=response.text
        add_message(turn_messages,"model",response_as_text)
        parsed_response=parse_response(response_as_text)

        if parsed_response[0] == "final":
            final_answer= parsed_response[1]
            add_message(turn_messages,"model",final_answer)
            break
        if parsed_response[0] == "error":
            final_answer= parsed_response[1]
            break
        _ ,name,args=parsed_response

        if name in TOOLS:
            try:
                observation=TOOLS[name](args)
            except Exception as e:
                print(f'error occurred and unable to execute the tool: {name} {e}')
                observation= f'error occurred and unable to execute the tool: {name} {e}'

        else:
            observation = f'Tool {name } is not available and the available tools are {TOOLS.keys()}'

        add_message(turn_messages,"user",f'Observation: {observation}')
    
    else:
        return f"unable to find the answer as the number of iterations completed"

    return final_answer

if __name__ =="__main__":
    history=[]
    while(True):
        question=input("You: ").strip()
        if question in {'exit','quit','q'}:
            sys.exit(0)
        print(run_agent_with_memory(question=question,history=history))



