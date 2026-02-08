import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import LLMToolEmulator, PIIMiddleware
from openai import RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')
"""
    middleware 의 경우, RPM이 커서 OPENAI 결제하여 전환함
"""

model = init_chat_model("gpt-5-nano", api_key=openai_api_key)

@tool
def save_customer_feedback(feedback: str) -> str:
    """고객 피드백을 저장하는 도구"""
    return f"📥 고객 피드백 저장 완료: {feedback}"

phone_number_detector_regex = r"\b(010)[-\s]?(\d{3,4})[-\s]?(\d{4})\b"

# 커스텀 PII 미들웨어 생성
phone_masking_middleware = PIIMiddleware(
    # pii_type: "phone_number" 라는 커스텀 이름 지정
    pii_type = "phone_number",
    # detector: 위에서 만든 정규식 전달
    detector = phone_number_detector_regex,
    # strategy: "mask" (마스킹)
    # 마스킹은 기본적으로 마지막 4자리를 제외하고 마스킹
    strategy = "mask",
    # apply_to_input: 사용자 입력에 적용
    apply_to_input = True
)

system_prompt = """
당신은 고객 피드백 수집 및 관리 전문 어시스턴트입니다. 
당신의 주요 역할은 다음과 같습니다:

1. **정보 추출 및 저장**: 사용자가 제공하는 피드백 내용과 연락처 정보를 파악하여 'save_customer_feedback' 도구를 사용해 저장하세요.
2. **개인정보 보호**: 사용자로부터 받은 전화번호 등 민감한 정보는 미들웨어에 의해 마스킹 처리(예: 010-****-5678)될 수 있습니다. 마스킹된 상태 그대로를 존중하며, 사용자에게 다시 확인을 요청할 필요는 없습니다.
3. **친절한 응대**: 정보 저장이 완료되면 사용자에게 감사를 표하고, 어떤 정보가 성공적으로 등록되었는지 요약해서 알려주세요.
4. **간결성**: 불필요한 서술은 피하고, 비즈니스 매너를 갖춘 간결한 말투를 사용하세요.
"""

agent = create_agent(
    model,
    tools=[save_customer_feedback],
    system_prompt=system_prompt,
    middleware=[
        phone_masking_middleware
    ]
)

try:
    prompt = "안녕하세요, 제 핸드폰 번호는 010-1234-5678 입니다. 등록해주세요."
    
    result = agent.invoke(
        {"messages": [{"role": "user", "content": prompt}]},
    )
    
    print(result["messages"][-1].content)
    print()
    print(result)
except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")       
