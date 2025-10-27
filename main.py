from langchain_gigachat import GigaChat
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

giga = GigaChat(
    model='GIGACHAT-2',
    credentials='key',
    verify_ssl_certs=False,
    temperature=0.4,
    streaming=True,
    callbacks=[StreamingStdOutCallbackHandler()]
)

history = InMemoryChatMessageHistory()
@tool
def searchInfo(quest: str) -> str:
    """
    Ищет актуальную информацию о крипторынке на этом сайте: https://ru.investing.com/crypto
    Args:
        quest: Поисковый запрос о криптовалютах, рынке, новостях или аналитике
    Returns:
        Строка с найденной информацией о крипторынке
    """
    return f'Результат поиска {quest}: актуальная информация о крипторынке'
tools = [searchInfo]

prompt = """Ты эксперт по криптовалюте. 
Помогай своему пользователю с криптовалютой"""

agent = create_agent(
    giga,
    tools=tools,
    system_prompt="Ты ассистент по криптовалютам"
)

agent_history = RunnableWithMessageHistory(
    agent,
    lambda _: history,
    input_messages_key="messages"
)
config = {"configurable": {"session_id": "user-1"}}

while True:
    a = input("Входное сообщение: ").strip()

    answer = agent_history.invoke({"messages": [HumanMessage(content=a)]}, config=config)
    print(answer["messages"][-1].content)