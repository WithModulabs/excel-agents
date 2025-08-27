import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# .env 파일 로드
load_dotenv()
from langchain.agents.agent_types import AgentType
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Any

# --- 1. 시스템 설정 및 프롬프트 정의 ---

# LangGraph의 상태 정의
class AgentState(TypedDict):
    dataframe: Any  # pandas DataFrame
    question: str   # 사용자의 원본 질문
    analysis_result: str  # 데이터 분석 에이전트의 결과 (코드 실행 결과)
    summary: str  # 요약 에이전트의 최종 결과
    chat_history: List[tuple[str, str]] # 채팅 기록 (사용자, AI)

# 데이터 분석가 에이전트를 위한 프롬프트 템플릿
ANALYSIS_PROMPT = """
당신은 Pandas DataFrame을 사용하여 데이터 분석을 수행하는 전문 Python 데이터 분석가입니다.

사용자의 질문에 답하기 위해 다음 지침을 따르세요:
1. 제공된 DataFrame (`df`)을 사용하여 Python 코드를 생성하고 실행해야 합니다.
2. 실행해야 할 코드는 `python_repl` 툴을 사용하십시오. 이 툴은 `df`라는 이름의 DataFrame에 접근할 수 있습니다.
3. 질문에 대한 답을 찾으면, 최종 답변을 'Final Answer:' 접두사로 시작하여 명확하게 제시하십시오.
4. 분석 과정에서 시각화가 필요하다면, matplotlib나 seaborn을 사용하여 그래프를 생성하는 코드를 작성하십시오. 생성된 그래프는 자동으로 사용자에게 표시됩니다.

질문: {question}
"""

# 인사이트 요약가 에이전트를 위한 프롬프트 템플릿
SUMMARY_PROMPT = """
당신은 데이터 분석 결과를 마케팅 팀원에게 보고하는 전문 커뮤니케이터입니다.

아래에 제공된 사용자의 원본 질문과 데이터 분석가의 분석 결과를 바탕으로, 비전문가도 이해하기 쉬운 보고서를 작성해주세요.

보고서는 다음 두 가지 섹션으로 구성되어야 합니다:

### 📊 분석 과정
- 데이터 분석가가 어떤 단계를 거쳐 질문에 대한 답을 찾았는지 간략하고 명확하게 설명합니다. (예: "전체 데이터에서 각 캠페인별 클릭률을 계산하고, 가장 높은 캠페인을 찾았습니다.")

### 💡 핵심 결과 및 인사이트
- 분석 결과가 무엇을 의미하는지 구체적으로 설명합니다.
- 이 결과를 통해 마케팅 팀이 어떤 비즈니스적 인사이트를 얻을 수 있는지, 또는 어떤 후속 조치를 고려해볼 수 있는지 제안합니다. (예: "A 캠페인의 클릭률이 15%로 가장 높게 나타났습니다. 이는 해당 캠페인의 광고 소재나 타겟팅 전략이 매우 효과적이었음을 의미하며, 다음 분기 캠페인 기획 시 A 캠페인의 성공 요인을 벤치마킹할 필요가 있습니다.")

---
**[입력 정보]**
- 사용자의 원본 질문: {question}
- 데이터 분석 결과: {analysis_result}
---

위 형식에 맞춰 보고서를 작성하세요.
"""

# --- 2. Streamlit UI 설정 ---

st.set_page_config(page_title="📊 AI 엑셀 분석 및 인사이트 도출 시스템", layout="wide")

st.title("🤖 AI 엑셀 분석 및 인사이트 도출 시스템")
st.markdown("마케팅 팀원을 위해 엑셀 데이터를 분석하고, 숨겨진 인사이트를 발견해 드립니다.")
st.markdown("---")

# 사이드바에 OpenAI API 키 설정 정보 표시
with st.sidebar:
    st.header("⚙️ 설정")
    
    # 환경변수에서 API 키 확인
    openai_api_key = os.getenv("OPENAI_API_KEY")
    
    if openai_api_key:
        st.success("✅ OpenAI API 키가 설정되었습니다.")
        st.markdown("**API 키 소스**: 환경변수 (.env 파일)")
    else:
        st.warning("⚠️ OpenAI API 키가 설정되지 않았습니다.")
        st.markdown("**.env 파일에 OPENAI_API_KEY를 설정해주세요.**")
        
        # 폴백으로 직접 입력 옵션 제공
        st.markdown("---")
        st.markdown("**임시 설정 (세션용)**")
        temp_api_key = st.text_input("OpenAI API Key", type="password", key="temp_api_key_input")
        if temp_api_key:
            openai_api_key = temp_api_key
            os.environ["OPENAI_API_KEY"] = temp_api_key
            st.info("💡 임시로 API 키가 설정되었습니다.")

    st.markdown("---")
    st.subheader("📋 사용 방법")
    st.markdown("1. .env 파일에 OpenAI API 키를 설정하세요.")
    st.markdown("2. 분석할 엑셀 파일을 업로드하세요.")
    st.markdown("3. 데이터에 대해 궁금한 점을 질문하세요.")
    st.markdown("4. '분석 시작' 버튼을 누르세요.")
    st.markdown("5. AI가 생성한 보고서를 확인하고, 채팅창에서 추가 질문을 할 수 있습니다.")


# --- 3. 에이전트 및 그래프 노드 정의 ---

def get_llm():
    """LLM 인스턴스를 생성하는 함수"""
    model = os.getenv("OPENAI_MODEL", "gpt-4-turbo")
    return ChatOpenAI(temperature=0, model=model, api_key=openai_api_key)

def data_analyst_node(state: AgentState):
    """데이터 분석 에이전트 노드"""
    st.session_state.messages.append(("system", "데이터 분석을 시작합니다..."))
    llm = get_llm()
    dataframe = state["dataframe"]
    question = state["question"]
    
    pandas_agent = create_pandas_dataframe_agent(
        llm,
        df=dataframe,
        agent_type=AgentType.OPENAI_FUNCTIONS,
        verbose=True, # 에이전트의 생각 과정을 터미널에 출력
        agent_executor_kwargs={"handle_parsing_errors": True}, # 파싱 에러 처리
        allow_dangerous_code=True # 코드 실행을 위한 보안 옵션
    )
    
    # 프롬프트를 적용하여 에이전트 실행
    prompt = ANALYSIS_PROMPT.format(question=question)
    result = pandas_agent.invoke({"input": prompt})
    
    st.session_state.messages.append(("system", "데이터 분석이 완료되었습니다. 이제 결과를 요약합니다."))
    return {"analysis_result": result["output"]}

def insight_summarizer_node(state: AgentState):
    """인사이트 요약 에이전트 노드"""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_template(SUMMARY_PROMPT)
    
    summarizer_chain = (
        RunnablePassthrough()
        | prompt
        | llm
        | StrOutputParser()
    )
    
    summary = summarizer_chain.invoke({
        "question": state["question"],
        "analysis_result": state["analysis_result"]
    })
    
    st.session_state.messages.append(("assistant", summary))
    return {"summary": summary}

# --- 4. LangGraph 워크플로우 구축 ---

# 그래프 생성
workflow = StateGraph(AgentState)

# 노드 추가
workflow.add_node("data_analyst", data_analyst_node)
workflow.add_node("insight_summarizer", insight_summarizer_node)

# 엣지(연결) 설정
workflow.set_entry_point("data_analyst")
workflow.add_edge("data_analyst", "insight_summarizer")
workflow.add_edge("insight_summarizer", END)

# 그래프 컴파일
app = workflow.compile()


# --- 5. 메인 애플리케이션 로직 ---

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "analysis_df" not in st.session_state:
    st.session_state.analysis_df = None
if "report" not in st.session_state:
    st.session_state.report = ""

# 파일 업로더
uploaded_file = st.file_uploader("분석할 엑셀 파일을 업로드하세요.", type=["xlsx"])

if uploaded_file:
    try:
        df = pd.read_excel(uploaded_file)
        st.session_state.analysis_df = df
        st.success("파일이 성공적으로 업로드되었습니다. 아래에 데이터 일부를 표시합니다.")
        st.dataframe(df.head())
        
        question = st.text_input("데이터에 대해 무엇이 궁금하신가요?", placeholder="예: 캠페인 별 광고 수익률(ROAS)을 계산하고 가장 높은 캠페인을 알려줘")
        
        if st.button("분석 시작"):
            if not openai_api_key:
                st.error("먼저 사이드바에서 OpenAI API 키를 입력해주세요.")
            elif not question:
                st.warning("질문을 입력해주세요.")
            else:
                st.session_state.messages = [("user", question)]
                st.session_state.report = "" # 이전 리포트 초기화
                
                with st.spinner('AI 에이전트가 데이터를 분석하고 있습니다... 잠시만 기다려주세요.'):
                    initial_state = {
                        "dataframe": df,
                        "question": question,
                        "chat_history": []
                    }
                    final_state = app.invoke(initial_state)
                    st.session_state.report = final_state['summary']
                    # 채팅 기록을 위해 요약 결과를 history에 추가
                    st.session_state.chat_history.append(("user", question))
                    st.session_state.chat_history.append(("assistant", final_state['summary']))

    except Exception as e:
        st.error(f"파일을 처리하는 중 오류가 발생했습니다: {e}")

# 분석 보고서 및 채팅창 표시
if st.session_state.report:
    st.markdown("---")
    st.subheader("🚀 분석 보고서")
    st.markdown(st.session_state.report)

    st.markdown("---")
    st.subheader("💬 추가 질문하기")

    # 이전 대화 내용 표시
    for author, message in st.session_state.chat_history:
        with st.chat_message(author):
            st.markdown(message)
    
    # 사용자 추가 질문 입력
    if follow_up_question := st.chat_input("보고서 내용에 대해 추가로 질문해보세요."):
        st.session_state.chat_history.append(("user", follow_up_question))
        with st.chat_message("user"):
            st.markdown(follow_up_question)

        with st.spinner('답변을 생성하는 중입니다...'):
            # 채팅을 위한 에이전트 재생성 및 호출
            llm = get_llm()
            chat_agent = create_pandas_dataframe_agent(
                llm,
                st.session_state.analysis_df,
                agent_type=AgentType.OPENAI_FUNCTIONS,
                verbose=True,
                agent_executor_kwargs={"handle_parsing_errors": True},
                allow_dangerous_code=True # 코드 실행을 위한 보안 옵션
            )
            
            # 채팅 기록을 컨텍스트에 포함하여 질문
            context = f"""
            이전 대화 내용:
            {st.session_state.chat_history}
            
            새로운 질문: {follow_up_question}
            """
            
            response = chat_agent.invoke({"input": context})
            answer = response['output']
            
            st.session_state.chat_history.append(("assistant", answer))
            with st.chat_message("assistant"):
                st.markdown(answer)

elif len(st.session_state.messages) > 0 and not st.session_state.report:
    # 분석이 진행 중일 때 메시지 표시
     with st.chat_message("system"):
        st.info("분석이 진행 중입니다. 잠시만 기다려주세요.")