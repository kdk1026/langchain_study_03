import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver


load_dotenv()

gemini_api_key = os.getenv('GEMINI_API_KEY')

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai", api_key=gemini_api_key)

tools = []
agent = create_agent(
    model,
    tools,
    checkpointer = InMemorySaver()
)

try:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "안녕하세요. 저는 레브레카입니다."}]},
        {"configurable": {"thread_id": "1"}}
    )
    # thread_id는 임의의 값
    
    # print(result)
    print(result["messages"][-1].content)

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "제 이름이 뭐라고 했죠?"}]},
        {"configurable": {"thread_id": "1"}}
    )

    print()
    print(result["messages"][-1].content)
    print()

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "지금까지 무슨 얘기 나눴죠?"}]},
        {"configurable": {"thread_id": "1"}}
    )

    for i, msg in enumerate(result["messages"]):
        print(f"--- Message {i+1} ---")
        print(msg.content)
        print()
except Exception as e:
    if "429" in str(e):
        print("대기 시간이 필요합니다. API 사용량이 초과되었습니다. (잠시 후 다시 시도)")
    else:
        print(f"오류 발생: {e}")
