import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnablePassthrough
from langchain_community.chat_message_histories import ChatMessageHistory
import os
from dotenv import load_dotenv
import time

# Importa as funções do db
from db import (
    listar_conversas,
    criar_nova_conversa,
    carregar_mensagens,
    salvar_mensagem,
    deletar_conversa,
    atualizar_titulo_conversa
)

# Carrega .env
load_dotenv()

# --- Configuração do LLM ---
try:
    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash-preview-09-2025",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        convert_system_message_to_human=True
    )
except Exception as e:
    st.error(f"Erro LLM: {e}")
    st.stop()

# --- Chain de Título ---
try:
    prompt_titulo_template = ChatPromptTemplate.from_template(
        "Gere um título muito curto e descritivo (máximo 5 palavras, idealmente 2-3) "
        "para uma conversa de chatbot que começa com a seguinte mensagem do usuário: "
        "'{primeira_mensagem}'. O título deve resumir o tópico principal. Responda APENAS "
        "com o título, sem introduções como 'Título:', sem aspas e sem pontuação final."
    )
    chain_gerar_titulo = RunnablePassthrough.assign(primeira_mensagem=lambda x: x['input']) | prompt_titulo_template | llm
    print("DEBUG: Chain de título criada.")
except Exception as e:
    st.warning(f"Aviso: Chain de título não criada: {e}")
    chain_gerar_titulo = None

# --- Configuração da Memória e Chain Principal ---
def get_session_history(session_id):
    if session_id is None:
        return ChatMessageHistory()
    mensagens_do_banco = carregar_mensagens(session_id)
    history = ChatMessageHistory()
    for msg in mensagens_do_banco:
        history.add_message(msg)
    return history

prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "Você é um assistente prestativo. Responda às perguntas do usuário da forma mais completa e educada possível."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)

try:
    chain_with_memory = RunnableWithMessageHistory(
        prompt_template | llm,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )
except Exception as e:
    st.error(f"Erro Chain Memória: {e}")
    st.stop()

# --- Interface Streamlit (NOVO LAYOUT) ---
st.set_page_config(page_title="Chatbot com MongoDB", layout="wide")
st.title("Chatbot com Gemini e MongoDB 💾🤖")

# --- ESTILO PERSONALIZADO (Visual Profissional Claro e Moderno) ---
st.markdown("""
    <style>
        :root {
            color-scheme: light !important;
        }

        body, .stApp {
            background-color: #fafafa !important;
            color: #1f2937 !important;
            font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif !important;
        }

        .block-container {
            background-color: #ffffff !important;
            border-radius: 16px !important;
            box-shadow: 0 4px 10px rgba(0,0,0,0.04);
            padding: 2rem 2.5rem !important;
            margin-top: 1rem !important;
        }

        h1, h2, h3, h4 {
            color: #111827 !important;
            font-weight: 700 !important;
        }

        div[data-baseweb="select"] > div {
            background-color: #ffffff !important;
            border: 1px solid #d1d5db !important;
            color: #111827 !important;
            border-radius: 10px !important;
            box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        }

        button[kind="primary"], button[kind="secondary"] {
            background: linear-gradient(135deg, #3b82f6, #2563eb) !important;
            color: white !important;
            font-weight: 600 !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.5rem 1rem !important;
            box-shadow: 0 2px 6px rgba(37,99,235,0.25);
            transition: all 0.2s ease-in-out;
        }
        button[kind="primary"]:hover, button[kind="secondary"]:hover {
            background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
            transform: translateY(-1px);
        }

        .stChatMessage {
            border-radius: 12px !important;
            margin-bottom: 0.8rem !important;
            padding: 0.8rem 1rem !important;
            transition: all 0.2s ease-in-out;
        }

        .stChatMessage[data-testid="stChatMessageUser"] div[data-testid="stMarkdownContainer"] {
            background-color: #e0f2fe !important;
            border: 1px solid #bae6fd !important;
            color: #0c4a6e !important;
            border-radius: 12px !important;
            padding: 0.8rem 1rem !important;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }

        .stChatMessage[data-testid="stChatMessageAssistant"] div[data-testid="stMarkdownContainer"],
        .stChatMessage[data-testid="stChatMessage"] div[data-testid="stMarkdownContainer"] {
            background-color: #f9fafb !important;
            border: 1px solid #e5e7eb !important;
            color: #111827 !important;
            border-radius: 12px !important;
            padding: 0.8rem 1rem !important;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }

        div[data-testid="stChatInput"] {
            background-color: #ffffff !important;
            border-top: 1px solid #e5e7eb !important;
        }

        textarea, input {
            background-color: #ffffff !important;
            color: #111827 !important;
            border: 1px solid #d1d5db !important;
            border-radius: 10px !important;
            padding: 0.6rem 0.8rem !important;
        }

        textarea:focus, input:focus {
            border-color: #2563eb !important;
            box-shadow: 0 0 0 2px rgba(37,99,235,0.25);
            outline: none !important;
        }

        .stAlert {
            background-color: #f0f9ff !important;
            border: 1px solid #bae6fd !important;
            color: #0c4a6e !important;
            border-radius: 10px !important;
        }

        hr {
            border: none !important;
            border-top: 1px solid #e5e7eb !important;
            margin: 1rem 0 !important;
        }

        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-thumb {
            background-color: #93c5fd;
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background-color: #60a5fa;
        }
    </style>
""", unsafe_allow_html=True)

# --- Carregamento de Dados ---
try:
    lista_de_conversas = listar_conversas()
except Exception as e:
    st.error(f"Erro ao carregar conversas: {e}")
    lista_de_conversas = []

if "conversa_ativa_id" not in st.session_state:
    st.session_state.conversa_ativa_id = None

# --- MENU SUPERIOR ---
options = [("Selecione um chat para carregar...", None)] + \
          [(c.get('titulo', f"ID: {c['id']}"), c['id']) for c in lista_de_conversas]

active_chat_id = st.session_state.get("conversa_ativa_id")
indices_map = {chat_id: i for i, (label, chat_id) in enumerate(options)}
current_index = indices_map.get(active_chat_id, 0)

col1, col2, col3 = st.columns([0.6, 0.2, 0.2], gap="small")

with col1:
    selecao_tupla = st.selectbox(
        "Histórico de Conversas",
        options=options,
        format_func=lambda x: x[0],
        index=current_index,
        key="chat_selector",
        label_visibility="collapsed"
    )
    id_selecionado = selecao_tupla[1]
    if id_selecionado != active_chat_id:
        st.session_state.conversa_ativa_id = id_selecionado
        st.rerun()

with col2:
    if st.button("➕ Novo Chat", use_container_width=True):
        st.session_state.conversa_ativa_id = None
        st.rerun()

with col3:
    if st.button("🗑️ Deletar Chat Atual", use_container_width=True, disabled=(active_chat_id is None)):
        try:
            if deletar_conversa(active_chat_id):
                st.toast(f"Conversa {active_chat_id} deletada.", icon="✅")
                st.session_state.conversa_ativa_id = None
                time.sleep(0.5)
                st.rerun()
            else:
                st.error(f"Erro ao deletar conversa {active_chat_id}.")
        except Exception as e:
            st.error(f"Erro inesperado ao deletar: {e}")

st.divider()

# --- Área Principal ---
chat_container = st.container(height=450)

with chat_container:
    if active_chat_id:
        try:
            chat_history_para_exibir = get_session_history(active_chat_id)
            for message in chat_history_para_exibir.messages:
                role = "ai" if isinstance(message, AIMessage) else "human"
                with st.chat_message(role):
                    st.markdown(message.content)
        except Exception as e:
            st.error(f"Erro ao carregar histórico: {e}")
    else:
        st.info("Selecione uma conversa acima ou comece um novo chat abaixo.")

st.divider()

# --- Input Principal ---
placeholder = "Digite sua mensagem..."
if prompt := st.chat_input(placeholder, key="chat_input_principal"):

    if active_chat_id:
        with st.chat_message("human"):
            st.markdown(prompt)
        if not salvar_mensagem(active_chat_id, "human", prompt):
            st.error("Erro ao salvar sua mensagem.")
            st.stop()
        try:
            with st.spinner("Digitando..."):
                response = chain_with_memory.invoke(
                    {"input": prompt},
                    config={"configurable": {"session_id": active_chat_id}}
                )
            if response and hasattr(response, 'content') and response.content.strip():
                if not salvar_mensagem(active_chat_id, "ai", response.content):
                    st.error("Erro ao salvar resposta da IA.")
                st.rerun()
            else:
                st.warning("O LLM retornou uma resposta vazia.")
        except Exception as e:
            st.error(f"Erro ao processar mensagem: {e}")

    else:
        try:
            novo_id = criar_nova_conversa()
        except Exception as e:
            st.error(f"Erro ao criar nova conversa: {e}")
            novo_id = None

        if novo_id:
            st.session_state.conversa_ativa_id = novo_id
            print(f"DEBUG: Novo chat criado (ID:{novo_id}). Mensagem: {prompt}")
            if not salvar_mensagem(novo_id, "human", prompt):
                st.error("Erro ao salvar primeira mensagem.")
                st.stop()
            try:
                with st.spinner("Digitando..."):
                    response = chain_with_memory.invoke(
                        {"input": prompt},
                        config={"configurable": {"session_id": novo_id}}
                    )
                if response and hasattr(response, 'content') and response.content.strip():
                    if not salvar_mensagem(novo_id, "ai", response.content):
                        st.error("Erro ao salvar resposta da IA.")
                    if chain_gerar_titulo:
                        try:
                            with st.spinner("Gerando título..."):
                                titulo_response = chain_gerar_titulo.invoke({"input": prompt})
                            if titulo_response and hasattr(titulo_response, 'content') and titulo_response.content.strip():
                                novo_titulo = titulo_response.content
                                if not atualizar_titulo_conversa(novo_id, novo_titulo):
                                    st.warning("Não foi possível salvar o título gerado.")
                            else:
                                st.warning("LLM não gerou um título válido.")
                        except Exception as e_titulo:
                            st.warning(f"Erro ao gerar título: {e_titulo}")
                    print("DEBUG: Recarregando após novo chat.")
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.warning("LLM retornou resposta vazia na primeira mensagem.")
            except Exception as e:
                st.error(f"Erro ao processar primeira mensagem: {e}")
        else:
            st.error("Falha ao criar nova conversa no banco.")
