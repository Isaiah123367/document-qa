import streamlit as st
from openai import OpenAI
from pypdf import PdfReader
import io

# Show title and description.
st.title("📄 HW1 - Document Question Answering")
st.write(
    "Upload a document below and ask a question about it – GPT will answer! "
    "To use this app, you need to provide an OpenAI API key, which you can get "
    "[here](https://platform.openai.com/account/api-keys)."
)


def read_pdf(uploaded_file):
    """Read a PDF file (uploaded via st.file_uploader) and return its text content."""
    reader = PdfReader(io.BytesIO(uploaded_file.read()))
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


# Ask user for their OpenAI API key via `st.text_input`.
# Alternatively, you can store the API key in `./.streamlit/secrets.toml`
# via `st.secrets`, see https://docs.streamlit.io/develop/concepts/connections/secrets-management
openai_api_key = st.text_input("OpenAI API Key", type="password")

if not openai_api_key:
    st.info("Please add your OpenAI API key to continue.", icon="🔑")
else:
    # Create an OpenAI client.
    client = OpenAI(api_key=openai_api_key)

    # Validate the key immediately, as soon as it's entered.
    try:
        client.models.list()
        st.success("API key validated!", icon="✅")
    except Exception as e:
        st.error(f"Invalid API key: {e}", icon="🚨")
        st.stop()

    # Let the user choose which model to use (for comparing the 4 models in item 3b).
    model = st.selectbox(
        "Choose a model",
        ("gpt-3.5-turbo", "gpt-4.1", "gpt-5-chat-latest", "gpt-5-nano"),
    )

    # Let the user upload a file via `st.file_uploader`. Only .pdf and .txt allowed.
    uploaded_file = st.file_uploader(
        "Upload a document (.pdf or .txt)", type=("pdf", "txt")
    )

    # Ask the user for a question via `st.text_area`.
    question = st.text_area(
        "Now ask a question about the document!",
        placeholder="Can you give me a short summary?",
        disabled=not uploaded_file,
    )

    if uploaded_file and question:
        # Process the uploaded file based on its extension.
        file_extension = uploaded_file.name.split(".")[-1]
        if file_extension == "txt":
            document = uploaded_file.read().decode()
        elif file_extension == "pdf":
            document = read_pdf(uploaded_file)
        else:
            st.error("Unsupported file type.")
            st.stop()

        messages = [
            {
                "role": "user",
                "content": f"Here's a document: {document} \n\n---\n\n {question}",
            }
        ]

        # Generate an answer using the OpenAI API and stream it to the app.
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
        )
        st.write_stream(stream)
