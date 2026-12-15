"""Démo : signal de 'style rumeur' d'un tweet source + navigation dans les scores PHEME.
Lancer :  streamlit run app/app.py   (depuis le dossier project)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
import streamlit as st

import config
from src import final

st.set_page_config(page_title="Signal rumeur (PHEME)", layout="wide")
st.title("Signal de style rumeur")
st.warning(config.DISCLAIMER)


@st.cache_resource
def load_bundle():
    return joblib.load(final.MODEL_PATH)


@st.cache_data
def load_scores():
    return pd.read_parquet(final.SCORES_PATH)


if not final.MODEL_PATH.exists() or not final.SCORES_PATH.exists():
    st.error("Modèle introuvable : lance d'abord notebooks/10_final.py")
    st.stop()

bundle, scores = load_bundle(), load_scores()
tab1, tab2, tab3 = st.tabs(["Tester un tweet", "Parcourir les threads PHEME", "À propos"])

with tab1:
    text = st.text_area("Texte du tweet source (en anglais)", height=120)
    lang_en = st.checkbox("Tweet en anglais", value=True)
    if st.button("Analyser") and text.strip():
        p = final.score_text(bundle, text, lang_en)
        c1, c2 = st.columns(2)
        c1.metric("Score de style rumeur", f"{p:.0%}")
        c2.metric("Seuil de signalement", f"{bundle['threshold']:.0%}")
        st.progress(min(max(p, 0.0), 1.0))
        if p >= bundle["threshold"]:
            st.info("Signalé : ce tweet ressemble aux tweets sources de rumeurs. À vérifier par un humain.")
        else:
            st.success("Non signalé. Cela ne veut pas dire que l'information est vraie.")
        st.caption("Ce score ne dit rien de la véracité : le modèle n'a pas de signal de véracité (voir le rapport).")

with tab2:
    c1, c2, c3 = st.columns(3)
    event = c1.selectbox("Événement", ["(tous)"] + sorted(scores["event"].unique()))
    label = c2.selectbox("Label PHEME", ["(tous)", "True", "False", "Unverified", "Non-rumour"])
    min_p = c3.slider("Score minimum", 0.0, 1.0, 0.0, 0.05)
    d = scores[scores["p_rumour_oof"] >= min_p]
    if event != "(tous)":
        d = d[d["event"] == event]
    if label != "(tous)":
        d = d[d["label"] == label]
    d = d.sort_values("p_rumour_oof", ascending=False)
    st.write(f"{len(d)} threads. Scores calculés hors de l'événement du thread (leave-one-event-out).")
    st.dataframe(d[["thread_id", "event", "label", "p_rumour_oof", "suspicion_w15", "flagged", "source_text"]]
                 .rename(columns={"p_rumour_oof": "score_rumeur", "suspicion_w15": "suspicion_cascade_15min"}),
                 use_container_width=True, hide_index=True)

with tab3:
    st.markdown(f"""
- Modèle : régression logistique sur le texte et des indicateurs simples du **tweet source** (PHEME, 9 événements).
- AUC hors-événement : **{bundle['auc_oof']:.2f}**. Le modèle repère le style des rumeurs, pas leur véracité.
- Les réponses (cascade) n'améliorent pas la détection ; la véracité True/False/Unverified n'est pas prédite mieux qu'un tirage au hasard.
- Une partie du signal vient du vocabulaire des événements. Le modèle peut mal généraliser à un nouvel événement.
- Le score de suspicion de cascade (Isolation Forest) est très faible comme signal : AUC proche de 0,55.
- {config.DISCLAIMER}
""")