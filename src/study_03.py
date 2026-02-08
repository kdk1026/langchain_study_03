import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent


load_dotenv()

gemini_api_key = os.getenv('GEMINI_API_KEY')

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai", api_key=gemini_api_key)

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

@tool
def multiply(a: int, b: int) -> int:
    """`a`와 `b` 곱셈.

    Args:
        a (int): First int
        b (int): Second int

    Returns:
        int: _description_
    """
    return a * b

@tool
def divide(a: int, b: int) -> int:
    """`a`와 `b` 나눗셈.

    Args:
        a (int): First int
        b (int): Second int

    Returns:
        int: _description_
    """
    return a / b

tools = [add, multiply, divide]
agent = create_agent(
    model, 
    tools, 
    system_prompt="당신은 유능한 수학 선생님입니다. 사칙 연산 요청 시 모든 단계에서 Tool을 이욯하시오."
)

try:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "42 + 3 * 23은 뭔가요?"}]}
    )
    
    # print(result)
    print(result["messages"][-1].content)
except Exception as e:
    if "429" in str(e):
        print("대기 시간이 필요합니다. API 사용량이 초과되었습니다. (잠시 후 다시 시도)")
    else:
        print(f"오류 발생: {e}")
