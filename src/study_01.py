import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent


load_dotenv()

gemini_api_key = os.getenv('GEMINI_API_KEY')

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai", api_key=gemini_api_key)

@tool
def get_weather(location: str) -> str:
    """ 특정 지역의 날씨 정보를 제공하는 도구 """
    return f"{location}의 날씨는 맑고, 영하 2도입니다."

agent = create_agent(model, tools=[get_weather])

try:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "서울 날씨 어때요?"}]}
    )
    
    # print(result)
    print(result["messages"][-1].content)
except Exception as e:
    if "429" in str(e):
        print("대기 시간이 필요합니다. API 사용량이 초과되었습니다. (잠시 후 다시 시도)")
    else:
        print(f"오류 발생: {e}")
