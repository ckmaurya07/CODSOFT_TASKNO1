import streamlit as st

from movie_genre import predict_top_genres, train_model


st.set_page_config(
    page_title="Movie Genre Predictor",
    page_icon="M",
    layout="centered",
)

st.title("Movie Genre Predictor")
st.write("Enter a movie plot to get genre suggestions.")


@st.cache_resource
def load_model():
    return train_model()


with st.spinner("Loading dataset and training the model..."):
    try:
        bundle = load_model()
    except Exception as exc:
        st.error(f"Unable to prepare the model: {exc}")
        st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Movies", f"{bundle['movie_count']:,}")
col2.metric("Genres", bundle["genre_count"])
col3.metric("Accuracy", f"{bundle['accuracy'] * 100:.2f}%")

plot = st.text_area(
    "Movie plot",
    height=180,
    placeholder="A young superhero fights dangerous villains to save the world...",
)

predict = st.button("Predict genre", type="primary", use_container_width=True)

if predict:
    if not plot.strip():
        st.warning("Please enter a movie plot.")
    else:
        with st.spinner("Predicting genre..."):
            predictions = predict_top_genres(plot, bundle)

        st.subheader("Top predictions")
        for genre, confidence in predictions:
            st.write(f"**{genre.title()}**")
            st.progress(confidence)
            st.caption(f"{confidence * 100:.2f}%")
