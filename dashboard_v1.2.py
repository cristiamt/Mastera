import streamlit as st
import os
import datetime
import pytz
import tensorflow as tf
from PIL import Image

# (As importações do analisador_bioacustico continuam as mesmas)
from analisador_bioacustico_v1_2 import (
    identificar_atividade, 
    verificar_regras, 
    formatar_tempo, 
    CLASSES, 
    SEGUNDOS_POR_IMAGEM,
    FUSO_HORARIO_BRASILIA,
    consultar_clima
)

# --- Configuração da Página ---
st.set_page_config(layout="wide")

# --- Cabeçalho ---
st.title("🐄 Dashboard de Monitoramento (V1.2)")
st.markdown("Faça o upload de um lote de imagens para simular e correlacionar o comportamento com o clima.")
st.divider()

# --- Cache do Modelo ---
@st.cache_resource
def carregar_modelo_ia():
    return tf.keras.models.load_model("modelo_espectrograma.h5")

modelo = carregar_modelo_ia()

# --- INPUTS DO UTILIZADOR (Simplificado) ---
st.header("1. Localização da Análise")
col_cfg1, col_cfg2 = st.columns(2)
with col_cfg1:
    cidade_input = st.text_input("Cidade", "Presidente Prudente")
with col_cfg2:
    estado_input = st.text_input("Estado (UF)", "SP")

st.divider()

# --- Interface de Upload ---
st.header("2. Faça o Upload do Lote de Imagens")
uploaded_files = st.file_uploader(
    "Escolha os ficheiros de espectrograma (.png)", type=["png"], accept_multiple_files=True
)

# --- Botão de Análise ---
st.header("3. Inicie a Análise")
if st.button("🚀 Analisar Lote e Clima"):
    # Validação dos inputs
    if not cidade_input or not estado_input:
        st.error("Por favor, insira a Cidade e o Estado.")
    elif not uploaded_files:
        st.warning("Por favor, faça o upload de pelo menos uma imagem.")
    else:
        # --- BUSCA A CHAVE DO NOSSO "COFRE" ---
        try:
            api_key = st.secrets["HG_BRASIL_API_KEY"]
        except KeyError:
            st.error("Chave de API não encontrada! Verifique o ficheiro .streamlit/secrets.toml")
            st.stop() # Para a execução se a chave não for encontrada

        # (O resto do código continua exatamente o mesmo...)
        with st.spinner("Buscando dados do clima..."):
            clima = consultar_clima(api_key, cidade_input, estado_input)
        
        # ... (todo o loop de análise das imagens) ...
        # (código do loop omitido para brevidade, mas é o mesmo de antes)
        dados_atuais = { "totais_segundos": {f"tempo_{c}": 0 for c in CLASSES}, "sequencia_atual": {"atividade": "nenhuma", "inicio_utc": datetime.datetime.now(pytz.utc).isoformat(), "duracao_segundos": 0, "ultimo_alerta_ocio_utc": None}}
        st.subheader("📊 Progresso da Análise")
        progress_bar = st.progress(0, text="Análise em progresso...")
        realtime_alert_container = st.container()
        tempo_inicio_simulacao = datetime.datetime.now(pytz.utc)
        for i, uploaded_file in enumerate(uploaded_files):
            tempo_atual_utc = tempo_inicio_simulacao + datetime.timedelta(seconds=i * SEGUNDOS_POR_IMAGEM)
            tempo_atual_brasilia = tempo_atual_utc.astimezone(FUSO_HORARIO_BRASILIA)
            with open(uploaded_file.name, "wb") as f: f.write(uploaded_file.getbuffer())
            nova_atividade = identificar_atividade(uploaded_file.name, modelo)
            dados_atuais["totais_segundos"][f"tempo_{nova_atividade}"] += SEGUNDOS_POR_IMAGEM
            seq = dados_atuais["sequencia_atual"]
            if nova_atividade == seq["atividade"]: seq["duracao_segundos"] += SEGUNDOS_POR_IMAGEM
            else: seq.update({"atividade": nova_atividade, "inicio_utc": tempo_atual_utc.isoformat(), "duracao_segundos": SEGUNDOS_POR_IMAGEM, "ultimo_alerta_ocio_utc": None})
            alertas_atuais = verificar_regras(dados_atuais, tempo_atual_utc, tempo_atual_brasilia)
            for msg, nivel in alertas_atuais:
                if nivel == "error": realtime_alert_container.error(msg)
            os.remove(uploaded_file.name)
            progress_bar.progress((i + 1) / len(uploaded_files), text=f"Analisando: {uploaded_file.name} [{tempo_atual_brasilia.strftime('%H:%M')}]")
        progress_bar.empty()
        st.success("✅ Análise e consulta do clima concluídas!")
        st.divider()

        # ... (toda a exibição do relatório final) ...
        # (código do relatório omitido para brevidade, mas é o mesmo de antes)
        st.header("📈 Relatório Final de Atividade")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("⏱️ Tempos Totais")
            for atividade_key, segundos in dados_atuais["totais_segundos"].items():
                st.metric(label=atividade_key.replace("tempo_", "").capitalize(), value=formatar_tempo(segundos))
        with col2:
            st.subheader("🔔 Resumo de Alertas")
            alertas_finais = verificar_regras(dados_atuais, tempo_atual_utc, tempo_atual_brasilia)
            if alertas_finais:
                for msg, nivel in alertas_finais:
                    if nivel == "error": st.error(msg)
                    else: st.warning(msg)
            else: st.success("Nenhum alerta gerado.")
        with col3:
            st.subheader("🌦️ Condições Climáticas")
            st.metric(label="Temperatura", value=f"{clima['temperatura']} °C")
            st.info(f"Descrição: {clima['descricao']}")