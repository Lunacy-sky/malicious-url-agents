"""Things that more than one screen needs."""
import streamlit as st

from urlagents.session import Session


# [TR] st.cache_resource: Streamlit her etkileşimde sayfa betiğini baştan çalıştırır; bu sayede Session (ve
#   arka planda çalışan ajanlar) kaybolmaz. Üç ekran da AYNI oturumu görür.
@st.cache_resource
def get_session() -> Session:
    """One session for the whole app. It survives a browser refresh while the agents are working."""
    return Session()


# [DEMO] "New session" düğmesi: config.yaml'daki değişiklik (parametre, ajanı kapatma) bundan sonra geçerli olur.
def new_session():
    """Reads config.yaml again and builds the agents anew. Files in the workspace stay."""
    get_session().stop()
    get_session.clear()


# [DEMO] "Clear results" düğmesi: New session + çalışma alanındaki eski sonuçları siler (1_..6_ dosyaları, modeller,
#   state.json). Sağdaki görev ajanları "pending"e döner, Results ekranı "No results yet" der. Ajanlar çalışırken
#   düğme kapalıdır: çalışan bir aracın dosyalarını silmek o adımı bozardı.
def clear_results():
    """Like New session, and also deletes the results of the old run from the workspace."""
    session = get_session()
    session.stop()
    session.ws.reset()
    get_session.clear()
