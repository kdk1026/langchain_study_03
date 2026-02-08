[공식 문서](https://docs.langchain.com/oss/python/langchain/middleware/built-in#pii-detection)

## detect Type
- [Built-in PII types](https://reference.langchain.com/python/langchain/middleware/#langchain.agents.middleware.PIIMiddleware)
- custom type (정규식 기반 탐지기 만들기)

## 블록 방식
- block : 에러 발생
- redact : 완전 마스킹
- mask : 부분 마스킹
- hash : 해싱

## 적용 시점
- apply_to_input : model 호출 전
- apply_to_output : model 호출 이후
- apply_to_tool_results : tool의 응답 메시지에 대한 블록