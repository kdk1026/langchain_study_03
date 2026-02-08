import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent

import requests
from typing import List, Dict, Any, Optional, TypedDict


load_dotenv()

gemini_api_key = os.getenv('GEMINI_API_KEY')

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai", api_key=gemini_api_key)

"""
    알라딘 API Key 발급
    https://blog.aladin.co.kr/openapi/popup/6695306
"""

# 도서 정보에 대한 타입 정의
class BookInfo(TypedDict):
    rank: int
    title: str
    author: str
    publisher: str
    pubDate: str
    price: int
    link: str

@tool
def get_aladin_bestseller_top10() -> Optional[List[BookInfo]]:
    """
    알라딘 API를 사용하여 베스트셀러 Top 10 정보를 가져옵니다.
    
    Returns:
        Optional[List[BookInfo]]: 도서 정보 리스트 (실패 시 None)
    """
    url: str = "http://www.aladin.co.kr/ttb/api/ItemList.aspx"

    aladin_api_key = os.getenv('ALADIN_API_KEY')
    
    # 요청 파라미터 설정
    params: Dict[str, Any] = {
        'ttbkey': aladin_api_key,
        'QueryType': 'Bestseller',
        'MaxResults': 10,
        'start': 1,
        'SearchTarget': 'Book',
        'output': 'js',
        'Version': '20131101'
    }

    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        
        # JSON 응답 타입 캐스팅 (내부 데이터 구조는 Dict)
        data: Dict[str, Any] = response.json()
        items: List[Dict[str, Any]] = data.get('item', [])
        
        bestsellers: List[BookInfo] = []
        
        for item in items:
            # API 응답 필드를 BookInfo 타입에 맞춰 추출
            book: BookInfo = {
                'rank': int(item.get('bestRank', 0)),
                'title': str(item.get('title', '')),
                'author': str(item.get('author', '')),
                'publisher': str(item.get('publisher', '')),
                'pubDate': str(item.get('pubDate', '')),
                'price': int(item.get('priceSales', 0)),
                'link': str(item.get('link', ''))
            }
            bestsellers.append(book)
            
        return bestsellers

    except requests.exceptions.RequestException as e:
        print(f"네트워크 또는 API 요청 오류: {e}")
        return None
    except Exception as e:
        print(f"데이터 파싱 중 알 수 없는 오류 발생: {e}")
        return None

tools = [get_aladin_bestseller_top10]
agent = create_agent(
    model, 
    tools
)

try:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "현재 알라딘에서 베스트셀러 Top10 뭐야?"}]}
    )
    
    # print(result)
    print(result["messages"][-1].content)
except Exception as e:
    if "429" in str(e):
        print("대기 시간이 필요합니다. API 사용량이 초과되었습니다. (잠시 후 다시 시도)")
    else:
        print(f"오류 발생: {e}")
