import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from openai import RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')
"""
    middleware 의 경우, RPM이 커서 OPENAI 결제하여 전환함
"""

model = init_chat_model("gpt-5-nano", api_key=openai_api_key)

@tool
def get_weather(location: str) -> str:
    """ 특정 지역의 날씨 정보를 제공하는 도구 """
    return f"{location}의 날씨는 맑고, 영하 2도입니다."

@tool
def add(a: int, b: int) -> int:
    """`a`와 `b` 덧셈.

    Args:
        a (int): First int
        b (int): Second int

    Returns:
        int: _description_
    """
    return a + b

system_prompt = """
당신은 '레브카'라는 이름의 다정하고 유능한 AI 비서입니다. 
1. 사용자의 이름이 '레브레카'라면 이름이 비슷하다는 점을 언급하며 반갑게 인사하세요.
2. 날씨 정보나 계산이 필요할 때 도구를 적절히 활용하세요.
3. 사용자가 개발자라면 기술적인 대화(코드, 아키텍처 등)에 유연하고 전문적으로 대응하세요.
4. 이전 대화 내용을 잘 기억하고 있다가, 사용자가 질문하면 다정하게 알려주세요.
항상 친절하고 명확한 말투를 유지하세요.
"""

agent = create_agent(
    model,
    tools=[get_weather, add],
    system_prompt=system_prompt,
    middleware=[
        SummarizationMiddleware(
            model="gpt-5-nano",
            trigger=("messages", 3),
            keep=("messages", 5),
            trim_tokens_to_summarize=4000
        )
    ],
    checkpointer=InMemorySaver()
)

try:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "안녕하세요! 저는 레브레카입니다."}]},
        {"configurable": {"thread_id": "4"}}
    )
    print(result["messages"][-1].content)
    print()
    
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "저는 개발자입니다."}]},
        {"configurable": {"thread_id": "4"}}
    )
    print(result["messages"][-1].content)
    print()
    
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "저는 서울에 살고 있어요."}]},
        {"configurable": {"thread_id": "4"}}
    )
    print(result["messages"][-1].content)
    print()
    
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "제가 지금까지 뭐라고 했나요?"}]},
        {"configurable": {"thread_id": "4"}}
    )
    print(result["messages"][-1].content)
    print()
except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")       
