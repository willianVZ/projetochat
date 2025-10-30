import pymongo
import os
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from bson import ObjectId  # Importante para lidar com IDs do Mongo
from datetime import datetime

# Carrega a MONGODB_URI do .env
load_dotenv()

# --- Configurações de Conexão ---
try:
    # Tenta conectar ao MongoDB Atlas
    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise ValueError("MONGODB_URI não foi definida no arquivo .env")
        
    client = pymongo.MongoClient(uri)
    
    # O Pymongo só confirma a conexão quando você faz uma operação.
    # Vamos forçar uma verificação.
    client.admin.command('ping')
    print("Conexão com MongoDB Atlas bem-sucedida!")

    # Define o banco de dados e as coleções
    # O nome do banco (ex: 'projeto_chat') já deve estar na sua MONGODB_URI
    db = client.get_default_database() 
    
    # Nossas "tabelas" agora são "coleções"
    colecao_conversas = db.conversas
    colecao_mensagens = db.mensagens

except Exception as e:
    print(f"Erro fatal ao conectar ao MongoDB: {e}")
    # Se não conectar, as funções abaixo falharão.
    # Em um app real, talvez quiséssemos parar o Streamlit aqui.
    client = None
    colecao_conversas = None
    colecao_mensagens = None

# --- Funções de Interação com o Banco ---

def configurar_banco():
    """Garante que os índices necessários existam para otimizar as buscas."""
    if not colecao_conversas or not colecao_mensagens:
        print("Conexão com o banco não estabelecida. Índices não criados.")
        return

    try:
        # Cria um índice na coleção de mensagens para buscar rapidamente 
        # mensagens por id_conversa
        colecao_mensagens.create_index([("id_conversa", pymongo.ASCENDING)])
        
        # Cria um índice na coleção de conversas para ordenar por data
        colecao_conversas.create_index([("data_criacao", pymongo.DESCENDING)])
        
        print("Índices do MongoDB verificados/criados com sucesso.")
    except Exception as e:
        print(f"Erro ao criar índices do MongoDB: {e}")


def listar_conversas():
    """Retorna uma lista de dicionários (id, titulo) das conversas."""
    if not colecao_conversas:
        return []

    conversas_formatadas = []
    try:
        # Busca todas as conversas, pegando apenas _id e titulo, 
        # ordenando pela data de criação
        cursor = colecao_conversas.find(
            {},  # Filtro: {} (todos os documentos)
            {"titulo": 1} # Projeção: {1} (apenas este campo)
        ).sort("data_criacao", pymongo.DESCENDING)

        for doc in cursor:
            # IMPORTANTE: Convertemos o ObjectId do Mongo para uma string.
            # O app.py espera um 'id' como string ou int. String é mais seguro.
            conversas_formatadas.append({
                "id": str(doc['_id']),
                "titulo": doc.get('titulo', 'Nova Conversa')
            })
            
    except Exception as err:
        print(f"Erro ao listar conversas: {err}")
        
    return conversas_formatadas


def criar_nova_conversa(titulo="Nova Conversa"):
    """Cria uma nova conversa e retorna seu ID (como string)."""
    if not colecao_conversas:
        return None

    try:
        documento = {
            "titulo": titulo,
            "data_criacao": datetime.now()
        }
        resultado = colecao_conversas.insert_one(documento)
        
        new_id = str(resultado.inserted_id) # Retorna o ID como string
        print(f"Nova conversa criada com ID: {new_id}")
        return new_id
        
    except Exception as err:
        print(f"Erro ao criar nova conversa: {err}")
        return None


def carregar_mensagens(id_conversa):
    """Carrega mensagens de uma conversa (pelo ID string) e retorna no formato LangChain."""
    if not colecao_mensagens or id_conversa is None:
        return []

    mensagens_langchain = []
    try:
        # IMPORTANTE: Convertemos o ID string de volta para ObjectId 
        # para que o MongoDB possa encontrá-lo
        obj_id = ObjectId(id_conversa)

        cursor = colecao_mensagens.find(
            {"id_conversa": obj_id} # Filtra pelo ID da conversa
        ).sort("data_envio", pymongo.ASCENDING) # Ordena pela data

        for msg in cursor:
            if msg['role'] == 'human':
                mensagens_langchain.append(HumanMessage(content=msg['content']))
            elif msg['role'] == 'ai':
                mensagens_langchain.append(AIMessage(content=msg['content']))

    except Exception as err:
        print(f"Erro ao carregar mensagens da conversa {id_conversa}: {err}")
        
    return mensagens_langchain


def salvar_mensagem(id_conversa, role, content):
    """Salva uma única mensagem no banco."""
    if not colecao_mensagens or not id_conversa or not content or not content.strip():
        print("Tentativa de salvar mensagem inválida ignorada.")
        return False

    try:
        # Converte o ID string para ObjectId
        obj_id = ObjectId(id_conversa)
        
        documento = {
            "id_conversa": obj_id,
            "role": role,
            "content": content,
            "data_envio": datetime.now()
        }
        colecao_mensagens.insert_one(documento)
        
        print(f"Mensagem salva (id_conversa: {id_conversa}, role: {role})")
        return True
        
    except Exception as err:
        print(f"Erro ao salvar mensagem na conversa {id_conversa}: {err}")
        return False

def deletar_conversa(id_conversa):
    """Deleta uma conversa E todas as suas mensagens."""
    if not colecao_conversas or not colecao_mensagens:
        return False

    try:
        # Converte o ID string para ObjectId
        obj_id = ObjectId(id_conversa)

        # No Mongo, não há "ON DELETE CASCADE". 
        # Precisamos deletar as mensagens E a conversa separadamente.

        # 1. Deleta as mensagens
        resultado_msg = colecao_mensagens.delete_many({"id_conversa": obj_id})
        print(f"{resultado_msg.deleted_count} mensagens deletadas para a conversa {id_conversa}.")

        # 2. Deleta a conversa
        resultado_conv = colecao_conversas.delete_one({"_id": obj_id})

        if resultado_conv.deleted_count > 0:
            print(f"Conversa ID {id_conversa} deletada com sucesso.")
            return True
        else:
            print(f"Nenhuma conversa encontrada com ID {id_conversa} para deletar.")
            return False

    except Exception as err:
        print(f"Erro ao deletar conversa ID {id_conversa}: {err}")
        return False


def atualizar_titulo_conversa(id_conversa, novo_titulo):
    """Atualiza o título de uma conversa existente."""
    if not colecao_conversas:
        return False

    try:
        # Converte o ID string para ObjectId
        obj_id = ObjectId(id_conversa)
        
        # Limpa o título
        titulo_limpo = novo_titulo.strip().strip('"').strip("'").replace("models/", "")[:250]

        resultado = colecao_conversas.update_one(
            {"_id": obj_id}, # Filtro: qual documento atualizar
            {"$set": {"titulo": titulo_limpo}} # Ação: definir o novo título
        )

        if resultado.modified_count > 0:
            print(f"Título da conversa ID {id_conversa} atualizado para: '{titulo_limpo}'")
            return True
        else:
            print(f"Nenhuma conversa encontrada com ID {id_conversa} para atualizar título.")
            return False
            
    except Exception as err:
        print(f"Erro ao atualizar título da conversa ID {id_conversa}: {err}")
        return False

# --- Bloco para Teste (Opcional) ---
# Se você rodar este arquivo diretamente (python db.py), ele configura os índices.
if __name__ == "_main_":
    print("Configurando o banco de dados MongoDB (verificando/criando índices)...")
    configurar_banco()
    print("\nTeste do db.py concluído.")