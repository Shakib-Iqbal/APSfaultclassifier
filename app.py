
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from io import BytesIO

# --------------------------------------------------
# LOAD MODEL AND THRESHOLD
# --------------------------------------------------

@st.cache_resource
def load_artifact():
    return joblib.load("aps_model.pkl")

artifact = load_artifact()

model = artifact["model"]
THRESHOLD = artifact["threshold"]


# --------------------------------------------------
# FEATURE NAMES
# --------------------------------------------------

features = [
    'aa_000', 'ag_000', 'ag_001', 'ag_002', 'ag_003',
    'ag_004', 'ag_005', 'ag_006', 'ag_007', 'ag_008',
    'ah_000', 'ai_000', 'al_000', 'am_0', 'an_000',
    'ao_000', 'ap_000', 'aq_000', 'ar_000', 'au_000',
    'ay_000', 'ay_004', 'ay_007', 'ay_008', 'ay_009',
    'az_000', 'az_001', 'az_002', 'az_003', 'az_004',
    'az_005', 'az_007', 'az_008', 'az_009', 'ba_000',
    'ba_001', 'ba_002', 'ba_003', 'ba_004', 'ba_005',
    'ba_006', 'ba_007', 'ba_008', 'ba_009', 'bb_000',
    'bc_000', 'bd_000', 'be_000', 'bg_000', 'bh_000',
    'bi_000', 'bj_000', 'bk_000', 'bl_000', 'bs_000',
    'bt_000', 'bu_000', 'bv_000', 'bx_000', 'by_000',
    'cc_000', 'ci_000', 'ck_000', 'cl_000', 'cn_000',
    'cn_001', 'cn_002', 'cn_003', 'cn_004', 'cn_005',
    'cn_006', 'cn_007', 'cn_008', 'cn_009', 'cq_000',
    'cs_000', 'cs_001', 'cs_002', 'cs_003', 'cs_004',
    'cs_005', 'cv_000', 'cx_000', 'dc_000', 'dd_000',
    'de_000', 'dn_000', 'do_000', 'dp_000', 'ds_000',
    'dt_000', 'eb_000', 'ec_00', 'ed_000', 'ee_000',
    'ee_001', 'ee_002', 'ee_003', 'ee_004', 'ee_005',
    'ee_006', 'ee_007'
]


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="APS Failure Prediction",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Air Pressure System Failure Prediction")

st.write(
    "Upload a CSV containing sensor attributes "
    "to generate APS failure predictions."
)

st.divider()


# --------------------------------------------------
# CSV UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Sensor Dataset (CSV)",
    type=["csv"]
)


if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset")

        st.write(f"Total Records: {len(df)}")
        st.write(f"Total Columns: {len(df.columns)}")

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        st.divider()

        # ------------------------------------------
        # VALIDATE FEATURES
        # ------------------------------------------

        missing_features = [
            col for col in features
            if col not in df.columns
        ]

        if missing_features:

            st.error(
                f"Missing {len(missing_features)} required features."
            )

            st.write("Missing columns:")
            st.write(missing_features)

        else:

            st.success("All 102 required features are present.")

            if st.button(
                "Generate Predictions",
                use_container_width=True
            ):

                with st.spinner("Generating predictions..."):

                    # ----------------------------------
                    # PREPARE INPUT
                    # ----------------------------------

                    X = df[features].copy()

                    # Convert features to numeric
                    for col in features:
                        original = X[col]
                        converted = pd.to_numeric(
                            original,
                            errors="coerce"
                        )

                        invalid = original.notna() & converted.isna()

                        if invalid.any():
                            raise ValueError(
                                f"Column '{col}' contains "
                                "non-numeric values."
                            )

                        X[col] = converted

                    # ----------------------------------
                    # PREDICTION PROBABILITIES
                    # ----------------------------------

                    probabilities = model.predict_proba(X)

                    failure_index = list(model.classes_).index(1)

                    failure_probabilities = probabilities[
                        :, failure_index
                    ]

                    # ----------------------------------
                    # APPLY THRESHOLD
                    # ----------------------------------

                    predictions = (
                        failure_probabilities >= THRESHOLD
                    ).astype(int)

                    # ----------------------------------
                    # ADD RESULTANT COLUMNS
                    # ----------------------------------

                    result_df = df.copy()

                    result_df["failure_probability"] = (
                        failure_probabilities
                    )

                    result_df["prediction"] = predictions

                    # ----------------------------------
                    # DISPLAY RESULTS
                    # ----------------------------------

                    st.success("Predictions generated successfully!")

                    st.subheader("Prediction Summary")

                    total_records = len(result_df)
                    failures = int(predictions.sum())
                    normal = total_records - failures

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Records",
                        total_records
                    )

                    col2.metric(
                        "Predicted Failures",
                        failures
                    )

                    col3.metric(
                        "Predicted Normal",
                        normal
                    )

                    st.write(
                        f"Decision Threshold: **{THRESHOLD:.2%}**"
                    )

                    st.divider()

                    st.subheader("Prediction Results")

                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    # ----------------------------------
                    # DOWNLOAD RESULTANT CSV
                    # ----------------------------------

                    csv_data = result_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Resultant CSV",
                        data=csv_data,
                        file_name="aps_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

    except Exception as e:
        st.error(f"Error: {e}")
