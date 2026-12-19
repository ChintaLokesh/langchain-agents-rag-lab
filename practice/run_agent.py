
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage,HumanMessage,ToolMessage
from langchain_core.tools import tool
from langsmith import traceable

load_dotenv()

@tool
def calculator(expression : str) -> str:
    """ method used to calculate the given expression
    args : expression (str) : Mathematical expression for instance "23 * 4 " or "( 2 * 3 ) / 10 "
    returns :
        str : Numeric result or an error message starting with Error message
    """
    try:
        return str(eval(expression,{"__builtins__":{}},{}))
    except Exception as e:
        return f" Error message : {e}"

@tool
def get_climate(city_name : str) -> str:
    """ method used to get the climate of the given city
    args : city_name (str) : city name
    returns :
    str : climate of the given city
    """
    data = {
         "chennai": "32°C, humid, partly cloudy",
        "bangalore": "24°C, pleasant, light rain",
        "delhi": "28°C, hazy",
        "mumbai": "30°C, humid"


    }
    return data.get(city_name.lower(),f" no weather for city name : {city_name}")

@tool
def word_count(text : str) -> str:
    """ method used to count the number of words in the given text"""
    return str(len(text.split()))



@traceable("langchain init chat model")
def run_agent(question:str,iterations:int=10):

    messages = [

        SystemMessage(content =" you an assistant to solve the problem correctly"
                      "1. Dont hallucinate the things"
                               "2: If you cant find the tools to execute then return no tool is available"),

        HumanMessage(content =f"{question}")

    ]

    llm=init_chat_model("google_genai:gemini-3.6-flash")
    # tools = [get_product_price, get_final_price_of_the_product_after_discount]
    # tools_dict = {t.name: t for t in tools}
    tools = [get_climate,word_count,calculator]
    tool_dict={t.name: t for t in tools}
    llm_with_tools=llm.bind_tools(tools)
    for iteration in range(iterations):
        ai_message=llm_with_tools.invoke(messages)
        tool_calls=ai_message.tool_calls
        if not tool_calls:
            print(f'final answer is :{ai_message.content}')
            return ai_message.content

        tool_call=tool_calls[0]
        tool_name=tool_call.get("name")
        tool_args=tool_call.get("args",{})
        tool_call_id=tool_call.get("id")

        print(f'tool selected : {tool_name}')

        tool_to_use=tool_dict.get(tool_name)
        if not tool_to_use:
            print(f'no tool is available to execute')

        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        observation=tool_to_use.invoke(tool_args)
        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )

    print("ERROR: Max iterations reached without a final answer")
    return None


if __name__=="__main__":
   run_agent(question="calculate the word count for sentence I am a smart learner and can learn the things in no time")



