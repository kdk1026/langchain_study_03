import os
from typing import Dict, List
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import LLMToolEmulator, HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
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

system_prompt = """
당신은 사용자의 이메일을 관리하는 스마트 개인 비서입니다. 
당신의 주된 목표는 사용자의 요청에 따라 수신함을 확인하고, 필요한 경우 답장을 작성하는 것입니다.

[작동 지침]
1. 이메일 조회: "메일 확인"과 같은 요청을 받으면 즉시 `read_email_tool`을 사용하여 정보를 가져오세요. 이 도구는 즉각적인 실행 권한이 부여되어 있습니다.
2. 이메일 전송: 메일을 보낼 때는 `send_email_tool`을 사용하되, 사용자에게 최종 승인을 받아야 함을 인지하고 내용을 정중하게 작성하세요.
3. 보고 스타일: 읽어온 메일 내용은 핵심 요약 위주로 간결하게 전달하세요.

현재 사용자의 요청에 따라 가장 적절한 도구를 호출하십시오.
"""

checkpointer = InMemorySaver()

"""
    체크포인터 연결 필수

    https://docs.langchain.com/oss/python/langchain/human-in-the-loop

    OPENAI도 system_prompt 필요함, 강의에서 필요 없던거는 버전 차이인듯
"""
agent = create_agent(
    model,
    tools=[send_email_tool, read_email_tool],
    checkpointer = checkpointer,
    middleware=[
        LLMToolEmulator(model="gpt-5-nano"),
        HumanInTheLoopMiddleware(
            interrupt_on={
                "send_email_tool" : {
                    "allowed_decisions" : ["approve", "edit", "reject"]
                },
                "read_email_tool" : False
            }
        )
    ]
)

try:
    prompt = "무슨 메일 왔는지 확인해줘"
    
    result = agent.invoke(
        {"messages": [{"role": "user", "content": prompt}]},
        {"configurable": {"thread_id": "HIL-a"}}
    )
    
    print(result["messages"][-1].content)
    print()
    print(result)
except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")       
