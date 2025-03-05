import streamlit as st
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration, AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import cv2
import yt_dlp
import librosa
import soundfile as sf
from googleapiclient.discovery import build
import os
from io import BytesIO
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain.retrievers.multi_query import MultiQueryRetriever
import pandas as pd
import pdfplumber
import pytesseract
from jiwer import wer
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer, util
from huggingface_hub import login

# Authenticate using Hugging Face token
login(token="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")


# YouTube API Setup
API_KEY = "AIzaSyAaPAeBsnaLq-3XE4n5syqXowJeM0CAE7c"  # Replace with your YouTube API Key

# Load models
blip_processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = AutoModelForImageTextToText.from_pretrained("Salesforce/blip-image-captioning-base")
whisper_processor = WhisperProcessor.from_pretrained("openai/whisper-base")
whisper_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base")

# Function Definitions for YouTube and Research functionalities

def get_youtube_service():
    return build("youtube", "v3", developerKey=API_KEY)

def search_youtube(query):
    youtube = get_youtube_service()
    request = youtube.search().list(
        part="snippet",
        maxResults=30,
        q=query,
        type="video"
    )
    response = request.execute()
    return response.get("items", [])


def display_video_results(videos):
    video_urls = []
    for video in videos:
        title = video["snippet"]["title"]
        video_id = video["id"]["videoId"]
        video_url = f"https://www.youtube.com/watch?v={video_id}"
        thumbnail_url = video["snippet"]["thumbnails"]["high"]["url"]

        st.write(f"### [{title}]({video_url})")
        st.image(thumbnail_url, width=300)
        if st.button(f"Process {video_url}"):
            process_video_frames_and_audio(video_url)
        video_urls.append(video_url)

    return video_urls

def generate_caption(image):
    inputs = blip_processor(image, return_tensors="pt").to(torch.device("cpu"))
    out = blip_model.generate(**inputs)
    caption = blip_processor.decode(out[0], skip_special_tokens=True)
    return caption

def transcribe_audio_in_chunks(audio_file, chunk_size=30):
    audio, sr = librosa.load(audio_file, sr=16000)
    total_duration = librosa.get_duration(y=audio, sr=sr)

    chunk_samples = chunk_size * sr
    transcripts = []

    for start_sample in range(0, len(audio), chunk_samples):
        end_sample = min(start_sample + chunk_samples, len(audio))
        audio_chunk = audio[start_sample:end_sample]

        inputs = whisper_processor(audio_chunk, return_tensors="pt", sampling_rate=sr).input_features
        transcription_ids = whisper_model.generate(inputs)
        transcription = whisper_processor.decode(transcription_ids[0], skip_special_tokens=True)
        transcripts.append(transcription)

    full_transcript = " ".join(transcripts)
    return full_transcript


def display_summary_cards(summary):
    st.markdown("### Research Summary")
    # Display the summary in a text area
    st.text_area("Research Summary", value=summary.content, height=300)

    # Provide a download button to save the summary as a text file
    st.download_button(
        label="Download Summary",
        data=summary.content,
        file_name="research_summary.txt",
        mime="text/plain"
    )


def process_video_frames_and_audio(video_url):
    """Process video frames and audio to generate captions and full transcriptions."""
    ydl_opts = {
        'format': '18/bestvideo+bestaudio/best',
        'noplaylist': True,
        'outtmpl': '%(id)s.%(ext)s',  # Save video with its YouTube ID as the file name
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info_dict = ydl.extract_info(video_url, download=True)
            video_file = info_dict.get('requested_downloads', [{}])[0].get('filepath')

        # Extract video frames with OpenCV
        cap = cv2.VideoCapture(video_file)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_step = max(1, frame_count // 5)  # Extract 5 frames evenly spaced

        st.write(f"Processing video: {video_file} (Total frames: {frame_count})")

        for i in range(0, frame_count, frame_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()

            if not ret:
                break

            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            st.image(image, caption=f"Frame {i}")

            caption = generate_caption(image)
            st.write(f"Caption: {caption}")

        cap.release()

        # Extract audio and transcribe in chunks
        audio_file = f"{info_dict['id']}.wav"
        audio, sr = librosa.load(video_file, sr=16000)
        sf.write(audio_file, audio, sr)

        st.write("Transcribing full audio in chunks...")
        transcription = transcribe_audio_in_chunks(audio_file)
        st.write(f"Full Audio Transcription: {transcription}")

        # Summarize the transcription
        # summary = summarize_transcript(transcription, model_name="mistral")
        # st.write(f"Summary: {summary}")
        st.write("Preparing the summary...")
        summary = summarize_transcript(transcription, model_name="mistral")

        # Display the summary in card format
        display_summary_cards(summary)

        # Clean up downloaded files
        os.remove(video_file)
        os.remove(audio_file)

    except Exception as e:
        st.error(f"Error processing video: {str(e)}")


def summarize_transcript(transcription, model_name="mistral"):
    """Summarizes the given transcription using the Mistral model."""
    try:
        llm = ChatOllama(model=model_name)

        prompt_template = ChatPromptTemplate.from_template(
            template="""You are an AI model trained to summarize long audio transcriptions.
    Given the following transcription, summarize the entire video and provide the important information.
    Summarize the following transcript into a concise academic research-style summary:
        Transcription: {transcription}
        Provide a structured summary with Introduction, Key Findings, and Conclusion."""





        )
        prompt = prompt_template.format(transcription=transcription)

        # Generate the summary using the LLM
        summary = llm.invoke(prompt)
        return summary

    except Exception as e:
        st.error(f"Error summarizing transcript: {str(e)}")
        return None


# Academic Paper Functions
def extract_pdf_text(uploaded_file):
    file_content = BytesIO(uploaded_file.read())
    loader = UnstructuredPDFLoader(file_path=None, file=file_content)
    return loader.load()


def filter_complex_metadata(document):
    for key, value in document.metadata.items():
        if isinstance(value, (str, int, float, bool)):
            continue
        elif value is None:
            document.metadata[key] = "None"
        else:
            del document.metadata[key]
    return document

# nomic-embed-text
def create_vector_db(data, model_name='mistral'):
    data = [filter_complex_metadata(doc) for doc in data]
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(data)

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=OllamaEmbeddings(model=model_name, show_progress=True),
        collection_name="local-rag"
    )
    return vector_db


def setup_retriever_and_llm(vector_db, model_name="mistral"):
    llm = ChatOllama(model=model_name)
    query_prompt = PromptTemplate(
        input_variables=["question"],
        template="""You are an AI language model assistant. Your task is to generate five different versions of the given user question to retrieve relevant documents from a vector database. By generating multiple perspectives on the user question, your goal is to help the user overcome some of the limitations of the distance-based similarity search. Provide these alternative questions separately by newline.
        Original question:{question}"""
    )

    retriever = MultiQueryRetriever.from_llm(
        vector_db.as_retriever(),
        llm,
        prompt=query_prompt
    )

    template = """Answer the question based ONLY on the following context:{context}. Question:{question}"""
    prompt = ChatPromptTemplate.from_template(template)

    chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )
    return chain


def extract_first_page_text(uploaded_file):
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            first_page = pdf.pages[0]
            image = first_page.to_image(resolution=150).original
            cropped_image = image.crop((0, 0, image.width, image.height // 2))
            text = pytesseract.image_to_string(cropped_image)
            return text.strip()
    except Exception as e:
        st.error(f"Error extracting text from image: {str(e)}")
    return None


def display_results_in_dataframe(results_list, headers_list):
    df_data = []
    for header, results in zip(headers_list, results_list):
        row = {"Publication Info": header}
        row.update(results)
        df_data.append(row)
    df = pd.DataFrame(df_data)
    st.dataframe(df)



# Main app
def main():
    st.title("Smart Multimodal LLM Assistant")

    page = st.selectbox("Select a page:",
                        ["Academic Papers Analysis","YouTube Video Search and Audio Transcription Extraction","YouTube Transcription Evaluation"])

    if page == "Academic Papers Analysis":
        st.header("Academic Papers Analysis")

        research_field = st.text_input("Enter the field of study (e.g., Social Innovation, Healthcare, AI):")
        model_name = st.selectbox("Select the model", ["deepseek-r1","mistral", "llama3", "gemma"])

        uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
        if uploaded_files:
            total_files = len(uploaded_files)
            progress_bar = st.progress(0)
            progress_message = st.empty()
            results_list = []
            headers_list = []

            for i, uploaded_file in enumerate(uploaded_files):
                progress_message.text(f"Processing document {i + 1}/{total_files}...")

                documents = extract_pdf_text(uploaded_file)
                vector_db = create_vector_db(documents, model_name=model_name)

                header_text = extract_first_page_text(uploaded_file)
                headers_list.append(header_text)

                chain = setup_retriever_and_llm(vector_db, model_name=model_name)

                questions = [
                    f"What are the key research questions addressed in the context of {research_field}?",
                    f"What theoretical perspectives are discussed regarding {research_field}?",
                    f"What hypotheses are made about the scalability of {research_field}?",
                    f"What methodologies are employed to study the growth of {research_field}?",
                    f"What are the main findings related to the scalability and impact of {research_field}?"
                ]

                results = {}
                for question in questions:
                    try:
                        answer = chain.invoke({"question": question})
                        results[question] = answer
                    except Exception as e:
                        st.error(f"Error processing question '{question}': {str(e)}")

                results_list.append(results)

                progress_percentage = int(((i + 1) / total_files) * 100)
                progress_bar.progress(progress_percentage)

            progress_message.text("Completed processing all documents.")

            # Display results for each document with the header in the first column
            display_results_in_dataframe(results_list, headers_list)

    elif page == "YouTube Video Search and Audio Transcription Extraction":
        st.header("YouTube Video Search and Audio Transcription Extraction")

        query = st.text_input("Enter a search query for YouTube:")
        if query:
            videos = search_youtube(query)
            video_urls = display_video_results(videos)

            # video_choice = st.selectbox("Select a video to process:", video_urls)
            # if st.button("Extract Frames and Transcribe Audio"):
            #     process_video_frames_and_audio(video_choice)
            # Display video URLs as clickable links
            # for video_url in video_urls:
            #     if st.button(f"Process {video_url}"):
            #         process_video_frames_and_audio(video_url)
    elif page == "YouTube Transcription Evaluation":
        # Initialize session state for performance metrics
        if "performance_metrics" not in st.session_state:
            st.session_state["performance_metrics"] = {
                "Word Error Rate (WER)": None,
                "BLEU Score": None,
                "ROUGE Score": None,
                "Semantic Similarity": None,
            }

        # Metrics Calculation Functions
        def calculate_wer(reference, hypothesis):
            """Calculate Word Error Rate (WER)."""
            return round((1 - wer(reference, hypothesis)) * 100, 2)

        def calculate_bleu(reference, hypothesis):
            """Calculate BLEU score."""
            return round(sentence_bleu([reference.split()], hypothesis.split()) * 100, 2)

        def calculate_rouge(reference, hypothesis):
            """Calculate ROUGE-L score."""
            scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
            scores = scorer.score(reference, hypothesis)
            rouge_l = scores['rougeL'].fmeasure
            return round(rouge_l * 100, 2)

        def calculate_semantic_similarity(reference, hypothesis):
            """Calculate Semantic Similarity using cosine similarity."""
            model = SentenceTransformer('all-MiniLM-L6-v2')
            embeddings1 = model.encode(reference, convert_to_tensor=True)
            embeddings2 = model.encode(hypothesis, convert_to_tensor=True)
            similarity = util.cos_sim(embeddings1, embeddings2).item()
            return round(similarity * 100, 2)

        # Function to display performance table
        def display_performance_table():
            """Display the performance metrics in a table format."""
            st.markdown("### System Performance and Evaluation")
            performance_data = {
                "Technique": ["Word Error Rate (WER)", "BLEU Score", "ROUGE Score", "Semantic Similarity"],
                "Score (%)": [
                    st.session_state["performance_metrics"]["Word Error Rate (WER)"],
                    st.session_state["performance_metrics"]["BLEU Score"],
                    st.session_state["performance_metrics"]["ROUGE Score"],
                    st.session_state["performance_metrics"]["Semantic Similarity"],
                ],
            }
            df = pd.DataFrame(performance_data)
            st.table(df)

        # Main functionality
        reference = st.text_area("Reference Text", "This is the reference transcript...")
        hypothesis = st.text_area("Generated Transcript", "This is the hypothesis transcript...")

        # Calculate metrics
        if st.button("Calculate Metrics"):
            st.session_state["performance_metrics"]["Word Error Rate (WER)"] = calculate_wer(reference, hypothesis)
            st.session_state["performance_metrics"]["BLEU Score"] = calculate_bleu(reference, hypothesis)
            st.session_state["performance_metrics"]["ROUGE Score"] = calculate_rouge(reference, hypothesis)
            st.session_state["performance_metrics"]["Semantic Similarity"] = calculate_semantic_similarity(reference,
                                                                                                           hypothesis)
            st.success("Metrics calculated!")

        # Display the performance table
        display_performance_table()

if __name__ == "__main__":
    main()
