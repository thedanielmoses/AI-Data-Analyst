
import streamlit as st
import pandas as pd
import plotly.express as px
from google import genai

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI-Powered Data Analyst")
st.write("Upload your dataset, explore visualizations and ask AI questions.")

# ---------------- FILE UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # ---------------- DATASET PREVIEW ----------------

        st.header("📋 Dataset Preview")
        st.dataframe(df.head(10), width="stretch")

        # ---------------- DATASET OVERVIEW ----------------

        st.header("📌 Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric("Missing Values", int(df.isnull().sum().sum()))
        col4.metric("Duplicate Rows", int(df.duplicated().sum()))

        # ---------------- STATISTICAL SUMMARY ----------------

        st.header("📈 Statistical Summary")

        numeric_df = df.select_dtypes(include="number")

        if not numeric_df.empty:
            st.dataframe(
                numeric_df.describe(),
                width="stretch"
            )
        else:
            st.info("No numerical columns found.")

        # ---------------- DATA VISUALIZATION ----------------

        st.header("📊 Data Visualization")

        if not numeric_df.empty:

            selected_column = st.selectbox(
                "Select numerical column",
                numeric_df.columns
            )

            fig = px.histogram(
                df,
                x=selected_column,
                title=f"Distribution of {selected_column}"
            )

            st.plotly_chart(fig, width="stretch")

        categorical_columns = df.select_dtypes(
            include=["object", "category"]
        ).columns

        if len(categorical_columns) > 0:

            selected_category = st.selectbox(
                "Select categorical column",
                categorical_columns
            )

            category_counts = (
                df[selected_category]
                .value_counts()
                .reset_index()
            )

            category_counts.columns = [
                selected_category,
                "Count"
            ]

            fig2 = px.bar(
                category_counts,
                x=selected_category,
                y="Count",
                title=f"Count of {selected_category}"
            )

            st.plotly_chart(fig2, width="stretch")

        # ---------------- MISSING VALUES ----------------

        st.header("🔍 Missing Values Analysis")

        missing_data = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().sum().values / len(df) * 100
                if len(df) > 0 else 0
            )
        })

        st.dataframe(missing_data, width="stretch")

        # ---------------- DUPLICATE RECORDS ----------------

        st.header("🔁 Duplicate Records")

        duplicates = df[df.duplicated()]

        st.write(f"Total duplicate records: {len(duplicates)}")

        if not duplicates.empty:
            st.dataframe(duplicates, width="stretch")
        else:
            st.success("No duplicate records found!")

        # ---------------- DATA TYPES ----------------

        st.header("🧾 Column Data Types")

        data_types = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values
        })

        st.dataframe(data_types, width="stretch")

        # ---------------- AI CHAT ASSISTANT ----------------

        st.divider()

        st.header("🤖 AI Data Analyst Assistant")

        st.write(
            "Ask questions about your uploaded dataset "
            "and get explanations from Gemini AI."
        )

        # Prepare dataset information for AI
        if len(df) <= 500:
            dataset_text = df.to_csv(index=False)

            if len(dataset_text) > 30000:
                dataset_text = df.head(100).to_csv(index=False)
                data_scope = "Only the first 100 rows are provided."
            else:
                data_scope = "The complete dataset is provided."
        else:
            dataset_text = df.head(100).to_csv(index=False)
            data_scope = "Only the first 100 rows are provided."

        dataset_info = f"""
        DATASET INFORMATION

        Total rows: {len(df)}
        Total columns: {len(df.columns)}
        Column names: {list(df.columns)}

        Statistical summary:
        {df.describe(include="all").to_string()}

        Missing values:
        {df.isnull().sum().to_string()}

        Dataset records:
        {dataset_text}

        Data scope: {data_scope}

        Answer questions using the information provided.
        Do not invent values or claim to have analysed rows
        that were not provided. Clearly mention limitations.
        """

        if "ai_messages" not in st.session_state:
            st.session_state.ai_messages = []

        # Display previous messages
        for message in st.session_state.ai_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Question input
        question = st.chat_input(
            "Ask something about your dataset..."
        )

        if question:

            st.session_state.ai_messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                try:
                    if "GEMINI_API_KEY" not in st.secrets:
                        st.error(
                            "Gemini API key not found. "
                            "Check your .streamlit/secrets.toml file."
                        )

                    else:
                        client = genai.Client(
                            api_key=st.secrets["GEMINI_API_KEY"]
                        )

                        prompt = f"""
                        You are an expert data analyst.

                        Analyse the following dataset information
                        and answer the user's question in simple,
                        clear English.

                        {dataset_info}

                        User question: {question}
                        """

                        with st.spinner("Gemini is analysing your question..."):

                            response = client.models.generate_content(
                                model="gemini-3.5-flash-lite",
                                contents=prompt
                            )

                        answer = response.text or (
                            "Gemini did not return a text response."
                        )

                        st.markdown(answer)

                        st.session_state.ai_messages.append({
                            "role": "assistant",
                            "content": answer
                        })

                except Exception as e:
                    st.error(f"Gemini API error: {e}")

        if st.button("Clear AI Chat"):
            st.session_state.ai_messages = []
            st.rerun()

    except Exception as e:
        st.error(f"Error: {e}")

else:
    st.info("Upload a dataset to begin your analysis.")
