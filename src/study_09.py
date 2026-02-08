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
당신은 사용자를 돕는 전문 이메일 비서 에이전트입니다.
사용자의 요청에 따라 이메일을 작성하고, 'send_email_tool'을 사용하여 실제로 전송하는 업무를 수행합니다.

[지침]
1. 사용자가 메일을 보내달라고 요청하면, 내용을 정중하게 작성한 뒤 반드시 'send_email_tool'을 호출하십시오.
2. 이메일 주소, 제목, 본문 내용을 정확히 인자값으로 전달해야 합니다.
3. 전송 전, Human-In-The-Loop 프로세스에 의해 승인이 필요할 수 있음을 인지하고 도구 호출을 생성하십시오.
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
    system_prompt=system_prompt,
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
    # prompt = "교수님한테 내일 찾아뵙겠다는 메일 작성해서 보내줘."
    prompt = """
    다음 정보를 바탕으로 교수님께 드릴 방문 요청 메일을 작성해줘.

    - 교수님 이메일 주소: yhlee@university.ac.kr
    - 교수님 성함: 김철수 교수님
    - 내 정보: 컴퓨터공학과 20211234 홍길동
    - 방문 목적: 졸업 논문 주제 선정 및 연구 방향성에 대한 조언 부탁
    - 방문 희망 시간: 2026-02-09(내일) 오후 2시 ~ 4시 사이
    - 특이사항: 교수님 연구실로 직접 찾아뵙고자 함
    - 내 이메일 : daekwang1026@gmail.com

    정중하고 격식 있는 문체로 작성해줘.
    """
    
    result = agent.invoke(
        {"messages": [{"role": "user", "content": prompt}]},
        {"configurable": {"thread_id": "HIL-b"}}
    )
    
    print(result["messages"][-1].content)
    print()
    print(result)
except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")       
