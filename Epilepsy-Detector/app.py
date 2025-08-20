import os
import pickle
import numpy as np
import pandas as pd
import mne
import streamlit as st
from typing import List


# Streamlit app configuration with wide layout for better visualization
st.set_page_config(
    page_title="EEG Analysis for Epilepsy Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Main page title with custom styling
st.markdown(
    """
    <h1 style="text-align:center; color:#2C3E50; font-weight:800;">
        EEG Analysis for Epilepsy Detection
    </h1>
    """,
    unsafe_allow_html=True,
)

# Sidebar for input controls - neatly grouped for better UX
st.sidebar.header("Upload & Parameters")

uploaded_file = st.sidebar.file_uploader(
    "🔄 Upload EEG Data (CSV file)", type=["csv"], help="Upload EEG CSV file with channels in columns"
)

record_time = st.sidebar.number_input(
    "⏳ Record Time (seconds)", min_value=1, max_value=600, value=30, step=1, help="Duration of EEG recording to analyze"
)

eye_on = st.sidebar.number_input(
    "👁️ Eye On Time (seconds)", min_value=0, max_value=record_time, value=0, step=1, help="Duration of eyes open state (optional)"
)

eye_off = st.sidebar.number_input(
    "🙈 Eye Off Time (seconds)", min_value=0, max_value=record_time, value=0, step=1, help="Duration of eyes closed state (optional)"
)

# Load pre-trained model in a cached resource fashion (recommended for objects like models)
@st.cache_resource
def load_model():
    MODEL_PATH = 'models/xgboost_model.pkl'
    with open(MODEL_PATH, 'rb') as model_file:
        return pickle.load(model_file)

xgb_model = load_model()


def is_allowed_file(filename: str) -> bool:
    return filename.lower().endswith('.csv')


def create_mne_epochs(eeg_df: pd.DataFrame, sfreq: float = 128., duration: float = 5., overlap: float = 1.) -> mne.Epochs:
    ch_names = list(eeg_df.columns)
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=['eeg'] * len(ch_names))
    info.set_montage('standard_1020')

    raw = mne.io.RawArray(eeg_df.T.values, info)
    raw.set_eeg_reference(ref_channels='average')
    raw.filter(l_freq=0.1, h_freq=45., fir_design='firwin', verbose=False)

    epochs = mne.make_fixed_length_epochs(raw, duration=duration, overlap=overlap, verbose=False)
    cleaned_epochs = epochs.drop_bad(reject_by_annotation=True)
    return cleaned_epochs


def extract_power_band_features(epochs: mne.Epochs) -> np.ndarray:
    FREQ_BANDS = {
        "delta": (0.5, 4.5),
        "theta": (4.5, 8.5),
        "alpha": (8.5, 11.5),
        "sigma": (11.5, 15.5),
        "beta": (15.5, 30.0),
        "gamma": (30.0, 45.0),
    }

    psd = epochs.compute_psd(method='welch', fmin=0.5, fmax=45, picks='eeg', verbose=False)
    psd_data, freqs = psd.get_data(return_freqs=True)

    psd_norm = psd_data / psd_data.sum(axis=-1, keepdims=True)

    features = []
    for (fmin, fmax) in FREQ_BANDS.values():
        band_mask = (freqs >= fmin) & (freqs < fmax)
        band_power = psd_norm[:, :, band_mask].mean(axis=-1)
        features.append(band_power)

    feature_matrix = np.concatenate(features, axis=1)
    return feature_matrix


def process_and_predict(filepath: str, record_time_sec: int, eye_on_sec: int, eye_off_sec: int) -> str:
    df = pd.read_csv(filepath)
    sampling_rate = 128

    expected_samples = record_time_sec * sampling_rate
    if df.shape[0] < expected_samples:
        raise ValueError(f"Insufficient data: Expected at least {expected_samples} samples for record time, got {df.shape[0]}.")

    df_eeg = df.iloc[:expected_samples, 1:15]

    epochs = create_mne_epochs(df_eeg, sfreq=sampling_rate, duration=5, overlap=1)
    if len(epochs) == 0:
        raise ValueError("No valid epochs found after preprocessing.")

    features = extract_power_band_features(epochs)
    predictions = xgb_model.predict(features)

    final_pred = int(np.round(predictions.mean()))
    label_map = {0: "Epilepsy", 1: "Control"}
    return label_map.get(final_pred, "Unknown")


def plot_psd(raw_data: np.ndarray, channel_names: List[str], sfreq: float = 128.) -> any:
    info = mne.create_info(ch_names=channel_names, sfreq=sfreq, ch_types=['eeg'] * len(channel_names))
    raw = mne.io.RawArray(raw_data, info)
    raw.set_montage('standard_1020')
    fig = raw.plot_psd(fmin=0.1, fmax=45, show=False)
    return fig


# Main workspace - results and visualization
def main_workspace():
    st.markdown("---")
    st.subheader("Result & Visualization")

    if st.session_state.get("prediction") is not None:
        st.success(f"### 🧠 Prediction: **{st.session_state.prediction}**")
        st.balloons()

    if st.session_state.get("psd_fig") is not None:
        st.subheader("Power Spectral Density (PSD)")
        st.pyplot(st.session_state.psd_fig)


# Execute prediction on button press with sidebar UI feedback
if st.sidebar.button("▶️ Run Prediction"):
    if uploaded_file is None:
        st.sidebar.error("Please upload a CSV file.")
    elif not is_allowed_file(uploaded_file.name):
        st.sidebar.error("Unsupported file type. Upload a CSV.")
    else:
        try:
            os.makedirs("uploads", exist_ok=True)
            file_path = os.path.join("uploads", uploaded_file.name)

            with open(file_path, "wb") as f_out:
                f_out.write(uploaded_file.getbuffer())

            with st.spinner("⏳ Processing EEG data and running prediction..."):
                prediction = process_and_predict(file_path, record_time, eye_on, eye_off)
                st.session_state.prediction = prediction

                eeg_df = pd.read_csv(file_path).iloc[:record_time * 128, 1:15]
                raw_eeg_data = eeg_df.to_numpy().T
                channels = list(eeg_df.columns)

                psd_fig = plot_psd(raw_eeg_data, channels, sfreq=128)
                st.session_state.psd_fig = psd_fig

            os.remove(file_path)

        except Exception as e:
            st.sidebar.error(f"Error: {e}")

# Display main workspace content if prediction done
main_workspace()


# Footer with subtle branding and info
st.markdown(
    """
    <hr style='margin-top: 3rem;'>
    <p style='text-align: center; color: #7f8c8d; font-size: 0.9rem;'>
        Developed by Your Name &ndash; Advanced EEG Epilepsy Detection &copy; 2025
    </p>
    """,
    unsafe_allow_html=True,
)
