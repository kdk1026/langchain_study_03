import os
from typing import Dict, List
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import LLMToolEmulator


load_dotenv()

gemini_api_key = os.getenv('GEMINI_API_KEY')

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai", api_key=gemini_api_key)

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
사용자의 요청을 수행하기 위해 반드시 다음 순서를 지키세요:
1. read_email_tool을 사용하여 최근 메일을 읽습니다.
2. 읽어온 메일의 발신자와 내용을 파악합니다.
3. 파악한 내용을 바탕으로 send_email_tool을 호출하여 답장을 보냅니다.
"""

agent = create_agent(
    model,
    tools=[send_email_tool, read_email_tool],
    system_prompt=system_message,
    middleware=[
        LLMToolEmulator(model="google_genai:gemini-2.5-flash")
    ]
)
"""
    버전 차이인지, 모델 차이인지 모르겠으나 system_prompt 가 있어야 tool 사용
    tool이 있는 경우, system_prompt 로 명확하게 제어하는 것을 권장한다고 AI도 답하기는 함
"""

try:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "최근 온 메일 확인하고 알아서 답장해줘."}]},
    )
    
    print(result["messages"][-1].content)
    print()
    print(result)
except Exception as e:
    if "429" in str(e):
        print("대기 시간이 필요합니다. API 사용량이 초과되었습니다. (잠시 후 다시 시도)")
    else:
        print(f"오류 발생: {e}")
