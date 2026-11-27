
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# STEP 2: Create a dataset of 15 sample research papers

papers = [
    {
        "paper_id": 1,
        "title": "Deep Learning for Brain Tumor Detection Using MRI Images",
        "authors": "Sample Research Group 1",
        "year": 2024,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This study explores the use of deep learning and convolutional neural networks for detecting and classifying brain tumors from MRI scans. Computer vision techniques are used to identify tumor regions and improve medical image analysis."
    },
    {
        "paper_id": 2,
        "title": "Automated Detection of Diabetic Retinopathy Using Fundus Images",
        "authors": "Sample Research Group 2",
        "year": 2023,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This research presents an automated computer vision system for identifying diabetic retinopathy from retinal fundus photographs. Image processing and convolutional neural networks help detect retinal abnormalities and support early disease diagnosis."
    },
    {
        "paper_id": 3,
        "title": "Pneumonia Classification Using Deep Learning and Chest X-Ray Images",
        "authors": "Sample Research Group 3",
        "year": 2024,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "The paper investigates deep learning methods for detecting pneumonia in chest X-ray images. Image classification algorithms identify abnormal lung patterns and assist medical professionals in analyzing radiological images."
    },
    {
        "paper_id": 4,
        "title": "Computer Vision Techniques for Breast Cancer Detection",
        "authors": "Sample Research Group 4",
        "year": 2022,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This study examines computer vision approaches for detecting breast cancer using mammography images. Image segmentation and machine learning techniques are applied to identify suspicious masses and improve diagnostic accuracy."
    },
    {
        "paper_id": 5,
        "title": "Retinal Disease Classification Using Optical Coherence Tomography",
        "authors": "Sample Research Group 5",
        "year": 2023,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This research focuses on classifying retinal diseases using optical coherence tomography images. Deep neural networks analyze medical images to identify abnormalities associated with retinal disorders."
    },
    {
        "paper_id": 6,
        "title": "Medical Image Segmentation Using Convolutional Neural Networks",
        "authors": "Sample Research Group 6",
        "year": 2025,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This paper investigates convolutional neural networks for medical image segmentation. The proposed methods identify important anatomical structures and disease regions in MRI, CT, and other medical imaging datasets."
    },
    {
        "paper_id": 7,
        "title": "Lung Cancer Detection from CT Scan Images Using Artificial Intelligence",
        "authors": "Sample Research Group 7",
        "year": 2024,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This study presents artificial intelligence and computer vision methods for detecting lung cancer from CT scan images. Image preprocessing and deep learning models are used to identify lung nodules and classify suspicious regions."
    },
    {
        "paper_id": 8,
        "title": "Skin Cancer Classification Using Image Processing and Deep Learning",
        "authors": "Sample Research Group 8",
        "year": 2023,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "The research develops an image classification approach for identifying skin cancer from dermoscopic images. Computer vision techniques extract visual features and deep learning models classify skin lesions."
    },
    {
        "paper_id": 9,
        "title": "Artificial Intelligence in Medical Image Analysis",
        "authors": "Sample Research Group 9",
        "year": 2025,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This paper discusses applications of artificial intelligence and computer vision in medical image analysis. It examines image classification, object detection, segmentation, and automated diagnosis using MRI, CT scans, and X-ray images."
    },
    {
        "paper_id": 10,
        "title": "Image Registration Techniques for Medical Imaging Systems",
        "authors": "Sample Research Group 10",
        "year": 2022,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This study explores medical image registration techniques that align images obtained from different medical imaging systems. Computer vision and image processing algorithms help compare anatomical structures across MRI and CT scans."
    },
    {
        "paper_id": 11,
        "title": "Ultrasound Image Analysis Using Machine Learning",
        "authors": "Sample Research Group 11",
        "year": 2023,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This research investigates machine learning techniques for analyzing ultrasound images. Image processing and automated segmentation are used to identify anatomical structures and assist clinical assessment."
    },
    {
        "paper_id": 12,
        "title": "Explainable Artificial Intelligence for Medical Image Diagnosis",
        "authors": "Sample Research Group 12",
        "year": 2025,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This paper explores explainable artificial intelligence in medical image diagnosis. Computer vision models analyze X-ray and MRI images, while explainability techniques help clinicians understand the visual regions influencing predictions."
    },
    {
        "paper_id": 13,
        "title": "Federated Learning for Privacy-Preserving Medical Image Classification",
        "authors": "Sample Research Group 13",
        "year": 2024,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This study examines federated learning for medical image classification across healthcare institutions. Deep learning models analyze medical images while reducing the need to share sensitive patient data."
    },
    {
        "paper_id": 14,
        "title": "Data Augmentation Methods for Medical Image Recognition",
        "authors": "Sample Research Group 14",
        "year": 2023,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This research evaluates image augmentation techniques for improving medical image recognition. Image transformations and deep learning help models identify diseases from limited medical imaging datasets."
    },
    {
        "paper_id": 15,
        "title": "Computer Vision for Surgical Instrument Detection",
        "authors": "Sample Research Group 15",
        "year": 2025,
        "publication": "Synthetic demonstration dataset",
        "source": "Educational sample record (not a published paper)",
        "abstract": "This paper investigates computer vision techniques for detecting and tracking surgical instruments in operation-room images. Object detection and image recognition methods support surgical monitoring and medical image understanding."
    }
]

import csv
import io
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Research Paper Finder",
    page_icon="📚",
    layout="wide"
)

st.markdown(
    """
    <style>
    .main-title {font-size: 2.35rem; font-weight: 750; margin-bottom: 0.15rem;}
    .sub-title {color: #687385; font-size: 1rem; margin-bottom: 1.2rem;}
    .paper-card {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 13px;
        padding: 1rem 1.15rem;
        margin: 0.7rem 0;
    }
    .paper-meta {color: #687385; font-size: 0.9rem;}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="main-title">📚 Research Paper Finder</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Enter a research topic to find the five most relevant papers from the sample dataset.</div>',
    unsafe_allow_html=True
)

st.warning(
    "Dataset note: all 15 records below are synthetic educational sample records. "
    "They are not real or verified published research papers."
)


@st.cache_resource
def build_search_index():
    """Create and cache the TF-IDF index for the sample research papers."""
    documents = [paper["title"] + " " + paper["abstract"] for paper in papers]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )
    tfidf_matrix = vectorizer.fit_transform(documents)
    return vectorizer, tfidf_matrix


vectorizer, tfidf_matrix = build_search_index()

with st.form("research_search_form"):
    query = st.text_input(
        "Enter your research topic",
        placeholder="Example: deep learning for medical image classification"
    )
    search_clicked = st.form_submit_button("Find top 5 papers", type="primary")

if search_clicked:
    if not query.strip():
        st.warning("Please enter a research topic before searching.")
    else:
        query_vector = vectorizer.transform([query.strip()])

        if query_vector.nnz == 0:
            st.error("No matching keywords found. Try different or more specific keywords.")
        else:
            scores = cosine_similarity(query_vector, tfidf_matrix)[0]
            ranked = sorted(
                range(len(scores)),
                key=lambda index: scores[index],
                reverse=True
            )
            top_five = ranked[:5]

            if not top_five or max(scores) == 0:
                st.info("No relevant papers were found. Try changing your research topic.")
            else:
                st.success("Top 5 relevant research papers")

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Papers displayed", len(top_five))
                with col2:
                    st.metric("Best similarity score", f"{scores[top_five[0]]:.4f}")

                # Prepare a CSV containing the same five results shown on screen.
                csv_buffer = io.StringIO()
                fieldnames = [
                    "rank", "title", "authors", "year", "publication",
                    "source", "similarity_score", "abstract"
                ]
                writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
                writer.writeheader()

                for rank, index in enumerate(top_five, start=1):
                    paper = papers[index]
                    writer.writerow({
                        "rank": rank,
                        "title": paper["title"],
                        "authors": paper["authors"],
                        "year": paper["year"],
                        "publication": paper["publication"],
                        "source": paper["source"],
                        "similarity_score": round(float(scores[index]), 4),
                        "abstract": paper["abstract"]
                    })

                st.download_button(
                    label="Download these 5 results as CSV",
                    data=csv_buffer.getvalue().encode("utf-8"),
                    file_name="top_5_research_papers.csv",
                    mime="text/csv"
                )

                for rank, index in enumerate(top_five, start=1):
                    paper = papers[index]
                    score = float(scores[index])
                    with st.container(border=True):
                        st.markdown(f"**{rank}. {paper['title']}**")
                        st.caption(
                            f"Authors: {paper['authors']}  |  Year: {paper['year']}  |  "
                            f"Similarity score: {score:.4f}"
                        )
                        short_abstract = paper["abstract"][:200]
                        if len(paper["abstract"]) > 200:
                            short_abstract += "..."
                        st.write(short_abstract)
                        with st.expander("View full abstract and record details"):
                            st.write(paper["abstract"])
                            st.write(f"**Publication:** {paper['publication']}")
                            st.write(f"**Source:** {paper['source']}")

st.divider()
st.caption(
    "Method used: TF-IDF (unigrams and bigrams, English stop words removed) "
    "and cosine similarity. Results are ranked by similarity score."
)
