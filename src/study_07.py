import os
from typing import Dict, List
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import LLMToolEmulator, TodoListMiddleware
from openai import RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')
"""
    middleware 의 경우, RPM이 커서 OPENAI 결제하여 전환함
"""

model = init_chat_model("gpt-5-nano", api_key=openai_api_key)

# 이메일 전송 도구
@tool
def send_email_tool(to: str, subject: str, body: str) -> str:
    """
    지정한 이메일 주소로 메일을 보내는 도구입니다.
    """
    return f"✅ 이메일이 성공적으로 전송되었습니다.\n수신자: {to}\n제목: {subject}\n내용: {body[:50]}..."


# 이메일 읽기 도구
@tool
def read_email_tool(limit: int = 3) -> List[Dict[str, str]]:
    """
    최근 받은 이메일 3개를 읽는 도구입니다.
    """
    return [
        {"sender": "test@example.com", "subject": "Test", "body": "Content"}
    ]

system_message = """
당신은 이메일 자동화 에이전트입니다. 
사용자의 요청을 수행하기 위해 [할 일 목록]을 관리하며 다음 단계를 엄격히 준수하세요.

1. **할 일 정의**: 요청을 받으면 수행해야 할 단계(메일 읽기, 요약 보고, 답장 전송)를 할 일 목록으로 구성합니다.
2. **순차 실행**:
    - 'read_email_tool'을 호출하여 최근 메일을 읽고 내용을 파악합니다. (할 일 완료 처리)
    - 파악한 내용을 사용자에게 요약 보고합니다.
    - 'send_email_tool'을 호출하여 적절한 답장을 보냅니다. (할 일 완료 처리)
3. **최종 보고**: 모든 작업이 끝나면 할 일 목록의 전체 진행 상황과 결과를 사용자에게 보고합니다.

반드시 TodoListMiddleware를 통해 현재 진행 상태를 기록하며 작업하세요.
"""

agent = create_agent(
    model,
    tools=[send_email_tool, read_email_tool],
    system_prompt=system_message,
    middleware=[
        LLMToolEmulator(model="gpt-5-nano"),
        TodoListMiddleware()
    ]
)

try:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "온 메일 다 확인한 뒤 나한테 요약해 보고해. 그 다음 답장 작성해 회신 보내줘. 마지막으로 어떻게 보냈는지 보고하고."}]},
    )
    
    print(result["messages"][-1].content)
    print()
    print(result)
except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")       
