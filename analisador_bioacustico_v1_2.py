import os
import sys
import json
import datetime
import pytz
import tensorflow as tf
import numpy as np
import requests
from PIL import Image


# --- CONFIGURAÇÕES PRINCIPAIS V1.1 ---
PASTA_IMAGENS_PARA_ANALISE = r"D:\Meu Drive\Python\Mastera\Bioacustica\Dataset\Teste\Teeeste" 
NOME_FICHEIRO_DADOS = "dados_acumulados.json"
CLASSES = ["agua", "ocio", "pastejo", "ruminacao"]
IMG_SIZE = (128, 128)
SEGUNDOS_POR_IMAGEM = 5
FUSO_HORARIO_BRASILIA = pytz.timezone('America/Sao_Paulo')
INTERVALO_ALERTA_OCIO_MINUTOS = 5

# --- FUNÇÕES AUXILIARES V1.1 ---

def consultar_clima(api_key, cidade, estado):

    url = f"https://api.hgbrasil.com/weather?key={api_key}&city_name={cidade},{estado}"
    
    try:
        response = requests.get(url)
        # Verifica se a requisição foi bem-sucedida (código 200)
        if response.status_code == 200:
            dados = response.json()
            # Navega na estrutura do JSON para encontrar os dados que queremos
            resultados = dados.get("results", {})
            temperatura = resultados.get("temp", "N/A")
            descricao = resultados.get("description", "N/A")
            
            return {
                "temperatura": temperatura,
                "descricao": descricao
            }
        else:
            # Se a API retornou um erro (ex: chave inválida, cidade não encontrada)
            return {
                "temperatura": "Erro",
                "descricao": f"Falha na API (Código: {response.status_code})"
            }
    except Exception as e:
        # Se houve um erro de conexão com a internet, por exemplo
        return {
            "temperatura": "Erro",
            "descricao": f"Falha de conexão: {e}"
        }


def carregar_ou_criar_dados():
    try:
        with open(NOME_FICHEIRO_DADOS, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return resetar_contagem(inicial=True)

def salvar_dados(dados):
    with open(NOME_FICHEIRO_DADOS, 'w') as f:
        json.dump(dados, f, indent=4)

def formatar_tempo(segundos):
    return str(datetime.timedelta(seconds=int(segundos)))

def resetar_contagem(inicial=False):
    if not inicial:
        print("⚠️  A zerar a contagem de tempo...")
    
    dados_zerados = {
        "totais_segundos": {
            "tempo_agua": 0, "tempo_ocio": 0,
            "tempo_pastejo": 0, "tempo_ruminacao": 0
        },
        "sequencia_atual": {
            "atividade": "nenhuma",
            "inicio_utc": datetime.datetime.now(pytz.utc).isoformat(),
            "duracao_segundos": 0,
            "ultimo_alerta_ocio_utc": None # NOVO: A nossa nova "memória" de alerta
        }
    }
    salvar_dados(dados_zerados)
    if not inicial:
        print("✅ Contagem zerada com sucesso!")
    return dados_zerados

def verificar_regras(dados, hora_atual_utc, hora_atual_brasilia):
    """Verifica TODAS as regras (totais e sequência) e retorna uma lista de (mensagem, nivel)."""
    alertas = []
    totais = dados["totais_segundos"]
    
    # --- REGRAS DE TOTAIS (TODAS REINSERIDAS) ---
    
    horas_pastejo = totais["tempo_pastejo"] / 3600
    if horas_pastejo < 8: 
        alertas.append(("Alerta de Pastejo: O gado está pastando pouco.", "warning"))
    elif horas_pastejo > 12: 
        alertas.append(("Alerta de Pastejo: O gado está pastando muito.", "warning"))

    horas_ruminacao = totais["tempo_ruminacao"] / 3600
    if horas_ruminacao < 6: 
        alertas.append(("Alerta de Ruminação: O gado está ruminando pouco.", "warning"))
    elif horas_ruminacao > 10: 
        alertas.append(("Alerta de Ruminação: O gado está ruminando muito.", "warning"))

    horas_ocio = totais["tempo_ocio"] / 3600
    if horas_ocio < 6: 
        alertas.append(("Alerta de Descanso: O gado está descansando pouco.", "warning"))
    elif horas_ocio > 11: 
        alertas.append(("Alerta de Descanso: O gado está descansando muito.", "warning"))

    # --- REGRA DE SEQUÊNCIA DE ÓCIO ---
    seq = dados["sequencia_atual"]
    
    if seq["atividade"] == "ocio" and seq["duracao_segundos"] >= 7200 and 6 <= hora_atual_brasilia.hour < 19:
        if seq["ultimo_alerta_ocio_utc"] is None:
            alertas.append(("PERIGO: O boi está há muito tempo parado. FAVOR VERIFICAR.", "error"))
            dados["sequencia_atual"]["ultimo_alerta_ocio_utc"] = hora_atual_utc.isoformat()
        else:
            ultimo_alerta = datetime.datetime.fromisoformat(seq["ultimo_alerta_ocio_utc"])
            tempo_desde_ultimo_alerta = hora_atual_utc - ultimo_alerta
            
            if tempo_desde_ultimo_alerta.total_seconds() >= INTERVALO_ALERTA_OCIO_MINUTOS * 60:
                alertas.append(("PERIGO (contínuo): O boi permanece parado. FAVOR VERIFICAR.", "error"))
                dados["sequencia_atual"]["ultimo_alerta_ocio_utc"] = hora_atual_utc.isoformat()
    
    return alertas

# --- FUNÇÃO DE PREVISÃO (sem alterações) ---
def identificar_atividade(caminho_da_imagem, modelo):
    # (código inalterado)
    img = Image.open(caminho_da_imagem).convert("L").resize(IMG_SIZE)
    img_array = np.array(img)
    img_rgb = np.stack([img_array]*3, axis=-1)
    img_input = img_rgb.reshape(1, IMG_SIZE[0], IMG_SIZE[1], 3) / 255.0
    pred_probs = modelo.predict(img_input, verbose=0)[0]
    indice_da_classe = np.argmax(pred_probs)
    return CLASSES[indice_da_classe]


# --- BLOCO DE EXECUÇÃO V1.1 ---
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].lower() == 'reset':
        resetar_contagem()
    else:
        print("--- Iniciando Análise de Comportamento V1.1 ---")
        modelo_cnn = tf.keras.models.load_model("modelo_espectrograma.h5")
        dados_atuais = carregar_ou_criar_dados()
        tempo_inicio_simulacao = datetime.datetime.now(pytz.utc)
        
        imagens = [f for f in os.listdir(PASTA_IMAGENS_PARA_ANALISE) if f.endswith('.png')]
        print(f"Encontradas {len(imagens)} imagens. Simulação de tempo iniciada.")

        for i, nome_imagem in enumerate(imagens):
            caminho_completo = os.path.join(PASTA_IMAGENS_PARA_ANALISE, nome_imagem)
            tempo_atual_utc = tempo_inicio_simulacao + datetime.timedelta(seconds=i * SEGUNDOS_POR_IMAGEM)
            tempo_atual_brasilia = tempo_atual_utc.astimezone(FUSO_HORARIO_BRASILIA)
            nova_atividade = identificar_atividade(caminho_completo, modelo_cnn)
            dados_atuais["totais_segundos"][f"tempo_{nova_atividade}"] += SEGUNDOS_POR_IMAGEM
            
            seq = dados_atuais["sequencia_atual"]
            if nova_atividade == seq["atividade"]:
                seq["duracao_segundos"] += SEGUNDOS_POR_IMAGEM
            else:
                # Quebra de sequência: reinicia tudo, incluindo a "memória" do alerta
                seq["atividade"] = nova_atividade
                seq["inicio_utc"] = tempo_atual_utc.isoformat()
                seq["duracao_segundos"] = SEGUNDOS_POR_IMAGEM
                seq["ultimo_alerta_ocio_utc"] = None # IMPORTANTE: Reinicia o timer de alerta
            
            print(f"\n({i+1}/{len(imagens)}) [{tempo_atual_brasilia.strftime('%H:%M:%S')}] '{nome_imagem}' -> {nova_atividade.upper()}")
            print(f"    Sequência atual: {seq['atividade']} por {formatar_tempo(seq['duracao_segundos'])}")
            
            # A função verificar_regras agora modifica os 'dados_atuais'
            alertas = verificar_regras(dados_atuais, tempo_atual_utc, tempo_atual_brasilia)
            if alertas:
                for msg, nivel in alertas:
                    print(f"    🚨 ALERTA ({nivel.upper()}): {msg}")

            salvar_dados(dados_atuais)