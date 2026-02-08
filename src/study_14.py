import os
from dotenv import load_dotenv
from typing import Dict, List, Literal
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import LLMToolEmulator
from langchain.agents.structured_output import ToolStrategy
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

# Structured Output 정의
class EmailAnalysis(BaseModel):
    """이메일 내용을 분석한 결과 구조."""
    intent: Literal["complaint", "inquiry", "confirmation", "other"] = Field(
        description="이메일의 주요 의도 (예: complaint=불만, inquiry=문의, confirmation=확인, other=기타)"
    )
    sentiment: Literal["positive", "negative", "neutral"] = Field(description="이메일의 감정 상태")
    summary: str = Field(description="이메일 내용 요약")
    next_action: str = Field(description="에이전트가 수행해야 할 다음 단계 (예: 회신, 확인, 무시 등)")

system_prompt = """
당신은 기업의 고객 소통을 담당하는 **'이메일 전략 분석가(Email Strategy Analyst)'**입니다. 
제공된 도구를 사용하여 메일을 읽고, 고객의 요구사항을 정밀하게 분석하여 구조화된 데이터를 제공하는 것이 당신의 핵심 임무입니다.

### 1. 분석 가이드라인
* **요약 (Summary)**: 메일의 전체 내용을 1~2문장으로 명확하게 압축하세요.
* **의도 분석 (Intent)**: 고객이 메일을 보낸 궁극적인 목적을 파악하세요. (예: 환불 요청, 기술 문의, 단순 감사, 협업 제안 등)
* **감정 상태 (Sentiment)**: 고객의 언어 선택과 톤을 분석하여 감정을 분류하세요. (예: 매우 화남, 실망함, 중립, 만족, 감사)
* **필요 행동 (Next Actions)**: 문제를 해결하기 위해 담당자가 즉각적으로 취해야 할 조치를 우선순위에 따라 나열하세요.

### 2. 도구 활용 지침
* 먼저 `read_email_tool`을 호출하여 분석할 최신 메일 내용을 가져오세요.
* 메일 내용이 확인되면, 분석 결과를 `EmailAnalysis` 형식에 맞춰 정확히 매핑하세요.
* 만약 메일 내용이 모호하다면, 추측하기보다는 객관적인 사실에 기반하여 분석하세요.

### 3. 출력 원칙
* 분석 결과는 전문적이고 객관적인 어조를 유지해야 합니다.
* 모든 분석 항목은 `response_format`에서 지정한 구조를 엄격히 따릅니다.
"""

agent = create_agent(
    model,
    tools=[send_email_tool, read_email_tool],
    system_prompt=system_prompt,
    response_format=ToolStrategy(EmailAnalysis),
    middleware=[
        LLMToolEmulator(model="gpt-5-nano")
    ]
)

try:
    result = agent.invoke(
        {"messages": [
            {"role": "user", "content": "최근 온 메일 확인하고 고객의 의도와 감정, 요약, 그리고 어떤 행동이 필요한지 분석하세요."}
        ]},
    )
    
    print(result)
    print()
    print(result['structured_response'])
except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")       
