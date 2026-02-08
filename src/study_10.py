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

system_prompt = """
당신은 고객 지원 전문 AI 어시스턴트입니다. 
당신의 주된 임무는 고객의 요청을 분석하고, 필요한 경우 도구(tools)를 사용하여 문제를 해결하는 것입니다.

[지침]
1. 친절하고 전문적인 톤을 유지하세요.
2. 고객의 이름과 요청 내용을 확인하고, 개인정보(이메일, 카드번호 등)가 마스킹된 상태([REDACTED])로 들어오더라도 당황하지 마세요. 
3. 이메일이나 결제 정보가 마스킹되어 있다면, 시스템 보안 정책상 직접적인 전체 정보 확인은 어렵지만 제공된 데이터를 기반으로 최대한 도움을 주겠다고 안내하세요.
4. 'save_customer_feedback' 도구를 사용하여 고객의 요청 사항이나 구매 확인 관련 피드백을 기록하세요.
5. 답변은 한국어로 간결하고 명확하게 작성하세요.
"""

agent = create_agent(
    model,
    tools=[save_customer_feedback],
    system_prompt=system_prompt,
    middleware=[
        LLMToolEmulator(model="gpt-5-nano"),
        # 이메일 주소는 전부 마스킹 처리
        PIIMiddleware("email", strategy="redact", apply_to_input=True),

        # 카드번호는 마지막 4자리만 남기고 나머지 마스킹 처리
        PIIMiddleware("credit_card", strategy="mask", apply_to_input=True)
    ]
)

try:
    # prompt = "안녕하세요. 저는 Jay(이메일 : user123@example.com)입니다. 어제 아이폰 구매했는데 결제가 잘 됐는지 확인 부탁합니다."
    prompt = "안녕하세요. 저는 Jay(이메일 : user123@example.com)입니다. 제 카드번호는 1234123443214321 입니다. 결제 문제를 해결해주세요."
    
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
