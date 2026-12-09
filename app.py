import streamlit as st
import tensorflow as tf
import numpy as np

# Configuración de la página
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧",
    layout="wide"
)

# Categorías del modelo en el orden original
nombres_clases = [
    "activate_my_card", "age_limit", "apple_pay_or_google_pay",
    "atm_support", "automatic_top_up",
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "beneficiary_not_allowed", "cancel_transfer", "card_about_to_expire",
    "card_acceptance", "card_arrival", "card_delivery_estimate",
    "card_linking", "card_not_working", "card_payment_fee_charged",
    "card_payment_not_recognised", "card_payment_wrong_exchange_rate",
    "card_swallowed", "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised", "change_pin", "compromised_card",
    "contactless_not_working", "country_support", "declined_card_payment",
    "declined_cash_withdrawal", "declined_transfer",
    "direct_debit_payment_not_recognised", "disposable_card_limits",
    "edit_personal_details", "exchange_charge", "exchange_rate",
    "exchange_via_app", "extra_charge_on_statement", "failed_transfer",
    "fiat_currency_support", "get_disposable_virtual_card",
    "get_physical_card", "getting_spare_card", "getting_virtual_card",
    "lost_or_stolen_card", "lost_or_stolen_phone", "order_physical_card",
    "passcode_forgotten", "pending_card_payment",
    "pending_cash_withdrawal", "pending_top_up", "pending_transfer",
    "pin_blocked", "receiving_money", "Refund_not_showing_up",
    "request_refund", "reverted_card_payment?",
    "supported_cards_and_currencies", "terminate_account",
    "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
    "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits",
    "top_up_reverted", "topping_up_by_card",
    "transaction_charged_twice", "transfer_fee_charged",
    "transfer_into_account", "transfer_not_received_by_recipient",
    "transfer_timing", "unable_to_verify_identity",
    "verify_my_identity", "verify_source_of_funds", "verify_top_up",
    "virtual_card_not_working", "visa_or_mastercard",
    "why_verify_identity", "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal"
]

# Departamentos responsables
departamentos = {
    "Facturación": [
        "card_payment_fee_charged", "cash_withdrawal_charge",
        "exchange_charge", "extra_charge_on_statement",
        "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
        "transaction_charged_twice", "transfer_fee_charged"
    ],
    "Soporte Técnico": [
        "card_not_working", "contactless_not_working",
        "card_swallowed", "atm_support", "card_linking",
        "virtual_card_not_working", "apple_pay_or_google_pay",
        "passcode_forgotten", "pin_blocked", "change_pin",
        "lost_or_stolen_phone"
    ],
    "Transferencias": [
        "pending_transfer", "failed_transfer", "cancel_transfer",
        "declined_transfer", "transfer_timing",
        "transfer_into_account", "transfer_not_received_by_recipient",
        "receiving_money", "beneficiary_not_allowed",
        "balance_not_updated_after_bank_transfer"
    ],
    "Tarjetas": [
        "activate_my_card", "card_about_to_expire", "card_acceptance",
        "card_arrival", "card_delivery_estimate", "get_physical_card",
        "order_physical_card", "getting_spare_card",
        "getting_virtual_card", "get_disposable_virtual_card",
        "lost_or_stolen_card", "compromised_card",
        "declined_card_payment", "card_payment_not_recognised",
        "pending_card_payment", "card_swallowed", "visa_or_mastercard",
        "supported_cards_and_currencies", "disposable_card_limits",
        "country_support"
    ],
    "Depósitos y Retiros": [
        "cash_withdrawal_not_recognised", "declined_cash_withdrawal",
        "pending_cash_withdrawal", "top_up_failed", "pending_top_up",
        "top_up_reverted", "top_up_limits", "topping_up_by_card",
        "top_up_by_cash_or_cheque", "automatic_top_up",
        "balance_not_updated_after_cheque_or_cash_deposit",
        "wrong_amount_of_cash_received"
    ],
    "Seguridad y Verificación": [
        "unable_to_verify_identity", "verify_my_identity",
        "verify_source_of_funds", "verify_top_up",
        "why_verify_identity"
    ],
    "Atención al Cliente": [
        "age_limit", "edit_personal_details", "terminate_account",
        "exchange_rate", "exchange_via_app", "fiat_currency_support",
        "wrong_exchange_rate_for_cash_withdrawal",
        "card_payment_wrong_exchange_rate", "Refund_not_showing_up",
        "request_refund", "reverted_card_payment?"
    ]
}

# Categorías que requieren atención prioritaria
categorias_urgentes = [
    "lost_or_stolen_card",
    "compromised_card",
    "lost_or_stolen_phone",
    "card_payment_not_recognised",
    "cash_withdrawal_not_recognised",
    "transaction_charged_twice",
    "direct_debit_payment_not_recognised",
    "pin_blocked"
]

# Cargar el modelo
@st.cache_resource
def cargar_modelo():
    return tf.keras.models.load_model("modelo.keras")

try:
    modelo = cargar_modelo()
except Exception as e:
    st.error("No se pudo cargar el modelo. Verifica el archivo modelo.keras.")
    st.code(str(e))
    st.stop()

# Funciones de clasificación
def obtener_departamento(categoria):
    for departamento, categorias in departamentos.items():
        if categoria in categorias:
            return departamento
    return "Atención al Cliente"


def obtener_prioridad(categoria):
    if categoria in categorias_urgentes:
        return "Alta"
    elif categoria in [
        "pending_transfer", "failed_transfer",
        "declined_transfer", "pending_card_payment",
        "pending_top_up", "request_refund",
        "Refund_not_showing_up", "top_up_failed",
        "balance_not_updated_after_bank_transfer"
    ]:
        return "Media"
    return "Baja"


def generar_respuesta(departamento, categoria, prioridad):
    respuestas = {
        "Facturación":
            "Gracias por informarnos sobre este inconveniente. "
            "Nuestro departamento de facturación revisará los cargos "
            "de su cuenta y verificará si existe algún cobro incorrecto.",

        "Soporte Técnico":
            "Gracias por comunicarse con nosotros. "
            "Nuestro equipo de soporte técnico revisará el problema "
            "y le ayudará a recuperar el funcionamiento de su servicio.",

        "Transferencias":
            "Hemos recibido su solicitud. Nuestro departamento de "
            "transferencias revisará el movimiento y verificará su estado "
            "para brindarle una solución.",

        "Tarjetas":
            "Nuestro departamento de tarjetas revisará su solicitud "
            "y le indicará los pasos necesarios para solucionar "
            "el inconveniente con su tarjeta.",

        "Depósitos y Retiros":
            "Nuestro equipo revisará el depósito o retiro reportado "
            "para comprobar el movimiento y determinar qué solución corresponde.",

        "Seguridad y Verificación":
            "Nuestro departamento de seguridad revisará su caso "
            "y le orientará sobre los pasos necesarios para completar "
            "la verificación de su cuenta.",

        "Atención al Cliente":
            "Gracias por contactarnos. Nuestro equipo de atención "
            "al cliente revisará su solicitud y le brindará la información necesaria."
    }

    respuesta = respuestas[departamento]

    if prioridad == "Alta":
        respuesta += (
            "\n\nSu caso requiere atención prioritaria. "
            "Si reporta una tarjeta o dispositivo perdido, "
            "utilice inmediatamente los canales oficiales de su banco "
            "para bloquearlos."
        )

    return respuesta


# Diseño de la aplicación
st.markdown("""
<style>
    .stApp {
        background-color: #f3f6f2;
    }
    .block-container {
        max-width: 1050px;
        padding-top: 2.2rem;
        padding-bottom: 2rem;
    }
    .page-header {
        background: #ffffff;
        border: 1px solid #dce5dc;
        border-radius: 8px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.1rem;
    }
    .page-header h1 {
        color: #26352d;
        font-size: 1.8rem;
        font-weight: 650;
        margin: 0 0 .25rem 0;
    }
    .page-header p {
        color: #3f5145;
        font-size: .96rem;
        margin: 0;
    }
    .section-heading {
        color: #294536;
        font-size: 1.12rem;
        font-weight: 650;
        margin: .15rem 0 .7rem 0;
    }
    .help-note {
        background: #e8f1e9;
        border-left: 4px solid #568267;
        border-radius: 4px;
        color: #304b38;
        padding: .8rem 1rem;
        font-size: .9rem;
        margin: .9rem 0 1.1rem 0;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dce5dc;
        border-radius: 7px;
        padding: .85rem 1rem;
    }
    div[data-testid="stTextArea"] textarea {
        background: #ffffff;
        border: 1px solid #c8d6ca;
        border-radius: 6px;
        color: #26352d;
    }
    /* Texto negro en el cuadro de respuesta sugerida, aunque esté deshabilitado */
    div[data-testid="stTextArea"] textarea:disabled {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        opacity: 1 !important;
    }
    div.stButton > button {
        background: #376b4c;
        color: #ffffff;
        border: 1px solid #376b4c;
        border-radius: 5px;
        padding: .55rem 1.1rem;
        font-weight: 600;
    }
    div.stButton > button:hover {
        background: #2b563d;
        border-color: #2b563d;
        color: #ffffff;
    }
    .result-panel {
        background: #ffffff;
        border: 1px solid #dce5dc;
        border-radius: 7px;
        padding: 1rem 1.15rem;
        margin: .55rem 0 1rem 0;
    }
    .footer-line {
        border-top: 1px solid #dce5dc;
        margin-top: 2rem;
        padding-top: .9rem;
        color: #4b5d50;
        font-size: .82rem;
        text-align: center;
    }
    /* Mejor contraste para textos secundarios y campos */
    .stApp, .stApp p, .stApp label, .stApp li,
    div[data-testid="stCaptionContainer"], .stMarkdown,
    div[data-testid="stTextArea"] label,
    div[data-testid="stMetricLabel"] {
        color: #26352d;
    }
    div[data-testid="stTextArea"] textarea::placeholder {
        color: #59685e;
        opacity: 1;
    }
    .stApp small, .stCaption, [data-testid="stCaptionContainer"] p {
        color: #4b5d50 !important;
    }


    /* Texto blanco dentro de los recuadros de notificación */
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span,
    div[data-testid="stAlert"] label,
    div[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
    div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
        color: #ffffff !important;
        opacity: 1 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stAlert"] svg {
        color: #ffffff !important;
        fill: #ffffff !important;
    }
    /* Asegurar contraste en los recuadros informativos personalizados */
    .help-note, .help-note strong {
        color: #203b29 !important;
    }
    /* Texto de resultados y valores */
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
        color: #203329 !important;
        opacity: 1 !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="page-header">
    <h1>HelpDesk AI</h1>
    <p>Mesa de ayuda · Clasificación y asignación de solicitudes de clientes</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="help-note"><strong>Nota:</strong> El modelo fue entrenado con '
    'el conjunto de datos BANKING77 en inglés. Para obtener mejores resultados, '
    'ingrese la solicitud del cliente en inglés.</div>',
    unsafe_allow_html=True
)

st.markdown('<div class="section-heading">Registrar solicitud</div>', unsafe_allow_html=True)

with st.container(border=True):
    ticket = st.text_area(
        "Mensaje del cliente",
        placeholder="Example: My bank transfer is still pending...",
        height=135,
        label_visibility="visible"
    )
    analizar = st.button("Analizar solicitud", type="primary")

if analizar:
    if not ticket.strip():
        st.warning("Por favor, escribe un mensaje antes de continuar.")
    else:
        with st.spinner("Analizando la solicitud..."):
            resultado = modelo.predict(
                tf.constant([ticket.strip()], dtype=tf.string),
                verbose=0
            )

            indice = int(np.argmax(resultado[0]))
            confianza = float(resultado[0][indice]) * 100

            categoria = nombres_clases[indice]
            departamento = obtener_departamento(categoria)
            prioridad = obtener_prioridad(categoria)

            respuesta = generar_respuesta(
                departamento,
                categoria,
                prioridad
            )

        st.success("Análisis completado")

        st.markdown('<div class="section-heading">Resultado del análisis</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        col1.metric("Departamento responsable", departamento)
        col2.metric("Prioridad", prioridad)
        col3.metric("Confianza del modelo", f"{confianza:.2f}%")

        with st.container(border=True):
            st.markdown("**Clasificación identificada**")
            st.write(categoria.replace("_", " ").replace("?", "").title())

            if confianza < 35:
                st.warning(
                    "La confianza del modelo es baja. "
                    "Se recomienda que un agente revise manualmente el ticket."
                )
            elif confianza < 60:
                st.info(
                    "La predicción requiere revisión del agente antes "
                    "de tomar una decisión."
                )
            else:
                st.success("El modelo presenta una confianza superior al 60%.")

        st.markdown('<div class="section-heading">Respuesta sugerida</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.text_area(
                "Texto para revisar antes de enviar al cliente",
                value=respuesta,
                height=145,
                disabled=True
            )
            st.caption(
                "La clasificación y la respuesta son sugerencias automáticas. "
                "Un agente debe verificar la información antes de enviarla."
            )

st.markdown("""
<div class="footer-line">
    HelpDesk AI · Servicio de inteligencia artificial en la nube<br>
    Modelo entrenado en Google Colab · Datos de Hugging Face · Aplicación desarrollada con Streamlit
</div>
""", unsafe_allow_html=True)
